//! Downloading the models plugins declare (`PluginManifest.models`) into Graft's own model folder:
//! a plan first (what is already there, what is left, the free space), then the files, each resumable
//! and hash-checked, with structured progress. Blocking; callers run it on a blocking thread.
//!
//! Layout under the model folder: `<kind>/<plugin>/<id>/…` for a folder, `<kind>/<plugin>/<file>` for
//! one file. Files arrive in a hidden staging folder next to the destination (`.<id>.download/`, never
//! indexed), so the model picker never sees half a model; the staging folder is moved into place once
//! every file verified, and a cancelled or failed download resumes from it next time.

mod disk;
mod fetch;
mod going;

pub use disk::{free_bytes, same_drive};
pub use fetch::{Sink, agent, fetch};
pub use going::{ATTEMPTS, CHECKING, Here, Tries};
// graft-ui still names it here; D2b moves those to graft_types.
use graft_types::fs_util::{self, size_label};

use super::DeclaredEntry;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

/// Kept free beyond the download itself.
pub const DISK_MARGIN: u64 = 256 << 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    Offline,
    Proxy,
    Tls,
    Network,
    /// The source wants a (valid) Hugging Face token: a gated model.
    Unauthorized,
    NotFound,
    Checksum,
    DiskFull,
    Io,
    Cancelled,
    Other,
}

impl ErrorKind {
    /// Worth another attempt from where it stopped.
    pub fn is_transient(self) -> bool {
        matches!(self, Self::Offline | Self::Proxy | Self::Network)
    }
}

/// A failed download, with a sentence that says what to do.
#[derive(
    Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema, thiserror::Error,
)]
#[error("{message}")]
pub struct DownloadError {
    pub kind: ErrorKind,
    pub message: String,
}

impl DownloadError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        let message = message.into();
        let advice = match kind {
            ErrorKind::Offline => {
                " (no network: check the connection, then retry; the download resumes)"
            }
            ErrorKind::Proxy => " (a proxy refused the connection: check HTTPS_PROXY, then retry)",
            ErrorKind::Network => " (retry: the download resumes where it stopped)",
            _ => "",
        };
        Self {
            kind,
            message: format!("{message}{advice}"),
        }
    }
}

/// One file of a plan.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct FilePlan {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    /// Already complete in the staging folder or the destination.
    pub done: bool,
    /// Bytes of an unfinished earlier download kept for resuming.
    pub partial: u64,
}

/// What a download will do, shown before it starts (the consent prompt) and checked again when it runs.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DownloadPlan {
    pub plugin: String,
    pub model: String,
    pub title: String,
    pub kind: String,
    pub folder: bool,
    /// Where the model is installed (host path).
    pub dest: PathBuf,
    /// Registry name once installed.
    pub name: String,
    /// `huggingface.co/<repo>@<revision>` or the URL hosts.
    pub source: String,
    /// A page for the source and its terms.
    pub page: Option<String>,
    pub license: Option<graft_types::LicenseInfo>,
    pub gated: bool,
    pub files: Vec<FilePlan>,
    pub total_bytes: u64,
    /// Still to download (partial bytes already on disk are not counted).
    pub download_bytes: u64,
    /// Free space on the model folder's volume, when the platform says.
    pub free_bytes: Option<u64>,
    /// Already complete: nothing to download.
    pub installed: bool,
}

impl DownloadPlan {
    /// The free-space problem, if any.
    pub fn space_problem(&self) -> Option<DownloadError> {
        let free = self.free_bytes?;
        let need = self.download_bytes + DISK_MARGIN;
        (free < need).then(|| {
            DownloadError::new(ErrorKind::DiskFull, format!("{} needs {} free on the model folder's drive, {} is free; free some space and retry", self.title, size_label(need), size_label(free)))
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DownloadState {
    Checking,
    Downloading,
    Verifying,
    Installing,
    Done,
    Failed,
    Cancelled,
}

/// Structured progress of one model download (the setup screen and the CLI both render it).
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DownloadProgress {
    pub plugin: String,
    pub model: String,
    pub title: String,
    pub state: DownloadState,
    /// The file being fetched (relative path).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    pub file_index: usize,
    pub files: usize,
    pub done_bytes: u64,
    pub total_bytes: u64,
    pub bytes_per_sec: u64,
    /// A retry, a resume, an error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub message: Option<String>,
}

fn staging_of(dest: &Path, folder: bool) -> PathBuf {
    let name = dest
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let parent = dest.parent().unwrap_or(dest);
    let _ = folder;
    parent.join(format!(".{name}.download"))
}

fn rel_path(base: &Path, rel: &str) -> PathBuf {
    rel.split('/')
        .fold(base.to_path_buf(), |p, part| p.join(part))
}

/// The destination of a declared model under `models_dir`.
pub fn destination(d: &DeclaredEntry, models_dir: &Path) -> PathBuf {
    rel_path(models_dir, &d.name)
}

/// What downloading `d` into `models_dir` involves now. A file in its place counts by its size; see [`plan_missing`].
pub fn plan(d: &DeclaredEntry, models_dir: &Path) -> DownloadPlan {
    plan_with(d, models_dir, &|_| true)
}

/// [`plan`] for a model the registry does not count as installed: a file in its place with the right size may be a wrong
/// one, so it is not taken for done. [`download`] checks it before anything is fetched.
pub fn plan_missing(d: &DeclaredEntry, models_dir: &Path) -> DownloadPlan {
    plan_with(d, models_dir, &|_| false)
}

fn plan_with(d: &DeclaredEntry, models_dir: &Path, trust: &dyn Fn(&str) -> bool) -> DownloadPlan {
    let dest = destination(d, models_dir);
    let staging = staging_of(&dest, d.model.folder);
    let files: Vec<FilePlan> = d
        .model
        .files
        .iter()
        .map(|f| {
            let (final_path, staged, part) = paths(&dest, &staging, d.model.folder, &f.path);
            let complete =
                |p: &Path| fs::metadata(p).is_ok_and(|m| m.is_file() && m.len() == f.size);
            let done = (trust(&f.path) && complete(&final_path)) || complete(&staged);
            let partial = if done {
                0
            } else {
                fs::metadata(&part).map_or(0, |m| m.len().min(f.size))
            };
            FilePlan {
                path: f.path.clone(),
                size: f.size,
                sha256: f.sha256.to_string(),
                done,
                partial,
            }
        })
        .collect();
    let total_bytes = d.model.total_bytes();
    let download_bytes = files
        .iter()
        .filter(|f| !f.done)
        .map(|f| f.size - f.partial)
        .sum();
    let installed = files.iter().all(|f| f.done) && dest.exists() && !staging.exists();
    DownloadPlan {
        plugin: d.plugin.to_string(),
        model: d.model.id.clone(),
        title: d.model.title.clone(),
        kind: d.model.kind.to_string(),
        folder: d.model.folder,
        free_bytes: free_bytes(dest.parent().unwrap_or(models_dir)),
        name: d.name.clone(),
        source: d.model.source_label(),
        page: d.model.source_page(),
        license: d.model.license.clone(),
        gated: d.model.gated,
        dest,
        files,
        total_bytes,
        download_bytes,
        installed,
    }
}

/// Bytes in the staging folder of `d`.
pub fn left_over(d: &DeclaredEntry, models_dir: &Path) -> u64 {
    let dest = destination(d, models_dir);
    let staging = staging_of(&dest, d.model.folder);
    let len = |p: &Path| fs::metadata(p).map_or(0, |m| m.len());
    let one = |f: &graft_types::DeclaredFile| {
        let (_, staged, part) = paths(&dest, &staging, d.model.folder, &f.path);
        len(&staged) + len(&part)
    };
    d.model.files.iter().map(one).sum()
}

/// Throws away what an unfinished download of `d` left under `models_dir`.
pub fn discard(d: &DeclaredEntry, models_dir: &Path) -> std::io::Result<()> {
    match fs_util::remove_dir_all(&staging_of(&destination(d, models_dir), d.model.folder)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// (installed path, verified path in staging, partial path in staging) of one file.
fn paths(dest: &Path, staging: &Path, folder: bool, rel: &str) -> (PathBuf, PathBuf, PathBuf) {
    if folder {
        let staged = rel_path(staging, rel);
        let part = PathBuf::from(format!("{}.part", staged.display()));
        (rel_path(dest, rel), staged, part)
    } else {
        let staged = staging.join("file");
        (dest.to_path_buf(), staged, staging.join("file.part"))
    }
}

/// Files in the place of the model that are not the declared ones: they have the right size and another content. They
/// stay until the right one is here. Called only for a model the caller wants downloaded, so one that is fine costs a read.
fn wrong_files(
    d: &DeclaredEntry,
    plan: &DownloadPlan,
    staging: &Path,
    cancel: &AtomicBool,
    reading: &dyn Fn(&str),
) -> Result<Vec<String>, DownloadError> {
    let mut wrong = Vec::new();
    for f in &d.model.files {
        let (final_path, _, _) = paths(&plan.dest, staging, plan.folder, &f.path);
        if !fs::metadata(&final_path).is_ok_and(|m| m.is_file() && m.len() == f.size) {
            continue;
        }
        reading(&f.path);
        let digest = fetch::hash_of(&final_path, cancel)
            .map_err(|e| DownloadError::new(ErrorKind::Io, format!("checking {}: {e}", f.path)))?;
        let Some(digest) = digest else {
            return Err(fetch::cancelled());
        };
        if digest != f.sha256.as_str() {
            tracing::warn!(
                "{} is not the declared file: it is downloaded again",
                final_path.display()
            );
            wrong.push(f.path.clone());
        }
    }
    Ok(wrong)
}

/// Downloads every missing file of `d`, verifies it and moves the model into place. A file that is there already is
/// checked first and fetched again when it is another one. `token` is the user's Hugging Face token (sent to
/// huggingface.co only). Returns the installed path.
pub fn download(
    d: &DeclaredEntry,
    models_dir: &Path,
    token: Option<&str>,
    cancel: &AtomicBool,
    progress: &(dyn Fn(DownloadProgress) + Sync),
) -> Result<PathBuf, DownloadError> {
    let mut plan = plan(d, models_dir);
    let found = plan.clone();
    let report = |state: DownloadState,
                  file: Option<String>,
                  index: usize,
                  done: u64,
                  rate: u64,
                  message: Option<String>| {
        progress(DownloadProgress {
            plugin: found.plugin.clone(),
            model: found.model.clone(),
            title: found.title.clone(),
            state,
            file,
            file_index: index,
            files: found.files.len(),
            done_bytes: done,
            total_bytes: found.total_bytes,
            bytes_per_sec: rate,
            message,
        })
    };
    report(
        DownloadState::Checking,
        None,
        0,
        plan.total_bytes - plan.download_bytes,
        0,
        None,
    );
    let reading = |file: &str| {
        let done = plan.total_bytes - plan.download_bytes;
        report(
            DownloadState::Verifying,
            Some(file.to_owned()),
            0,
            done,
            0,
            None,
        );
    };
    match wrong_files(
        d,
        &plan,
        &staging_of(&plan.dest, plan.folder),
        cancel,
        &reading,
    ) {
        Ok(wrong) if wrong.is_empty() => {}
        Ok(wrong) => plan = plan_with(d, models_dir, &|f| !wrong.iter().any(|w| w == f)),
        Err(e) => {
            let state = match e.kind {
                ErrorKind::Cancelled => DownloadState::Cancelled,
                _ => DownloadState::Failed,
            };
            report(state, None, 0, 0, 0, Some(e.message.clone()));
            return Err(e);
        }
    }
    if plan.installed {
        report(
            DownloadState::Done,
            None,
            plan.files.len(),
            plan.total_bytes,
            0,
            Some("already installed".into()),
        );
        return Ok(plan.dest);
    }
    if let Some(e) = plan.space_problem() {
        report(
            DownloadState::Failed,
            None,
            0,
            0,
            0,
            Some(e.message.clone()),
        );
        return Err(e);
    }
    let staging = staging_of(&plan.dest, plan.folder);
    let result = fetch_all(d, &plan, &staging, token, cancel, &report);
    match result {
        Ok(()) => {}
        Err(e) => {
            let state = if e.kind == ErrorKind::Cancelled {
                DownloadState::Cancelled
            } else {
                DownloadState::Failed
            };
            report(state, None, 0, 0, 0, Some(e.message.clone()));
            return Err(e);
        }
    }
    report(
        DownloadState::Installing,
        None,
        plan.files.len(),
        plan.total_bytes,
        0,
        None,
    );
    install(&plan, &staging).map_err(|e| {
        DownloadError::new(
            ErrorKind::Io,
            format!("moving {} into place: {e}", plan.title),
        )
    })?;
    report(
        DownloadState::Done,
        None,
        plan.files.len(),
        plan.total_bytes,
        0,
        None,
    );
    Ok(plan.dest)
}

type Report<'a> = dyn Fn(DownloadState, Option<String>, usize, u64, u64, Option<String>) + 'a;

fn fetch_all(
    d: &DeclaredEntry,
    plan: &DownloadPlan,
    staging: &Path,
    token: Option<&str>,
    cancel: &AtomicBool,
    report: &Report<'_>,
) -> Result<(), DownloadError> {
    let agent = fetch::agent();
    let mut before: u64 = plan.files.iter().filter(|f| f.done).map(|f| f.size).sum();
    let started = Instant::now();
    let start_bytes: u64 = before + plan.files.iter().map(|f| f.partial).sum::<u64>();
    for (i, (f, fp)) in d.model.files.iter().zip(&plan.files).enumerate() {
        if fp.done {
            continue;
        }
        let (_, staged, part) = paths(&plan.dest, staging, plan.folder, &f.path);
        let url = d.model.url_of(f).ok_or_else(|| {
            DownloadError::new(ErrorKind::Other, format!("{} has no URL", f.path))
        })?;
        let base = before;
        let last = std::cell::Cell::new(Instant::now() - Duration::from_secs(1));
        // What is here of it, also while the connection is lost.
        let here = std::cell::Cell::new(base + fp.partial);
        let on_bytes = |n: u64| {
            here.set(base + n);
            if last.get().elapsed() < Duration::from_millis(250) && n < f.size {
                return;
            }
            last.set(Instant::now());
            let secs = started.elapsed().as_secs_f64().max(0.001);
            let rate = ((base + n).saturating_sub(start_bytes) as f64 / secs) as u64;
            report(
                DownloadState::Downloading,
                Some(f.path.clone()),
                i,
                base + n,
                rate,
                None,
            );
        };
        let note = |m: String| {
            report(
                DownloadState::Downloading,
                Some(f.path.clone()),
                i,
                here.get(),
                0,
                Some(m),
            )
        };
        let sink = fetch::Sink {
            progress: &on_bytes,
            note: &note,
            cancel,
        };
        fetch::fetch(&agent, &url, token, &part, f.size, f.sha256.as_str(), &sink)?;
        report(
            DownloadState::Verifying,
            Some(f.path.clone()),
            i,
            base + f.size,
            0,
            None,
        );
        // Retried on Windows: a scanner opens a file that just arrived, which blocks the rename a moment.
        fs_util::rename(&part, &staged)
            .map_err(|e| DownloadError::new(ErrorKind::Io, format!("finishing {}: {e}", f.path)))?;
        before += f.size;
    }
    Ok(())
}

/// Moves verified files from staging into the destination and removes the staging folder. Every move
/// and removal is retried on Windows ([`fs_util::retry_busy`]): a folder cannot be renamed there while
/// any file in it is open, and scanners open multi-gigabyte files that just arrived for a while.
fn install(plan: &DownloadPlan, staging: &Path) -> std::io::Result<()> {
    if let Some(parent) = plan.dest.parent() {
        fs::create_dir_all(parent)?;
    }
    if !plan.folder {
        let staged = staging.join("file");
        if staged.exists() {
            fs_util::rename(&staged, &plan.dest)?;
        }
        return fs_util::remove_dir_all(staging).or_else(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Ok(())
            } else {
                Err(e)
            }
        });
    }
    if !plan.dest.exists() {
        // One rename: the folder appears complete or not at all.
        return fs_util::rename(staging, &plan.dest);
    }
    for f in &plan.files {
        let staged = rel_path(staging, &f.path);
        if staged.exists() {
            let to = rel_path(&plan.dest, &f.path);
            if let Some(dir) = to.parent() {
                fs::create_dir_all(dir)?;
            }
            fs_util::rename(&staged, &to)?;
        }
    }
    fs_util::remove_dir_all(staging)
}

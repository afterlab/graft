//! Installing a model a source described ([`crate::sources`]) into Graft's model folder, through Graft's
//! downloader: every file with a published sha256 goes through `graft_registry::download` (staging
//! folder, resume, size and hash check, then one move into place); a plain link without a hash through
//! [`plain`], which computes the sha256 while it arrives. Files land in ComfyUI-style subfolders
//! (`checkpoints/`, `loras/`, …) so the registry gives them their kind. Blocking: callers run it on a
//! blocking thread and rescan the registry afterwards (then record the verified hashes).

mod plain;

use crate::sources::{Auth, Host, NetworkSettings, ResolvedFile, ResolvedModel, offline_error};
use graft_registry::DeclaredEntry;
use graft_registry::download::{
    self, DISK_MARGIN, DownloadError, DownloadProgress, DownloadState, ErrorKind, free_bytes,
};
use graft_types::fs_util::size_label;
use graft_types::{
    DeclaredFile, DeclaredModel, ModelDownloadSource, ModelKind, PluginName, Sha256,
};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

/// One installed file and its verified sha256.
#[derive(Clone, Debug)]
pub struct InstalledFile {
    pub path: PathBuf,
    pub sha256: String,
    /// False when it was already there.
    pub fresh: bool,
}

/// Where `f` is installed under `models_dir`.
pub fn destination(f: &ResolvedFile, models_dir: &Path) -> PathBuf {
    models_dir.join(&f.folder).join(&f.name)
}

/// The file is in place already (same size; for a hashed file the registry may know it by hash too,
/// see [`installed_anywhere`]).
pub fn in_place(f: &ResolvedFile, models_dir: &Path) -> bool {
    std::fs::metadata(destination(f, models_dir))
        .is_ok_and(|m| m.is_file() && (f.size == 0 || m.len() == f.size))
}

/// Where the downloader keeps what has arrived of `f` until it is whole and checked (a hidden folder beside the
/// destination, which the model lists never see).
fn staging(f: &ResolvedFile, models_dir: &Path) -> PathBuf {
    let dest = destination(f, models_dir);
    let name = dest.file_name().map(|n| n.to_string_lossy().into_owned());
    let parent = dest.parent().unwrap_or(models_dir);
    parent.join(format!(".{}.download", name.unwrap_or_default()))
}

/// How many bytes of `f` an interrupted download left: the next [`install`] goes on from there. 0 when the file is in
/// place already or nothing came.
pub fn partial_bytes(f: &ResolvedFile, models_dir: &Path) -> u64 {
    if in_place(f, models_dir) {
        return 0;
    }
    let staging = staging(f, models_dir);
    let len = |name: &str| std::fs::metadata(staging.join(name)).map_or(0, |m| m.len());
    len("file").max(len("file.part")).min(f.size)
}

/// Throws away what an interrupted download of `f` left (Cancel; Pause keeps it).
pub fn discard(f: &ResolvedFile, models_dir: &Path) -> std::io::Result<()> {
    match graft_types::fs_util::remove_dir_all(&staging(f, models_dir)) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e),
        _ => Ok(()),
    }
}

/// The registry entry with this file's sha256, wherever it lives (any model folder).
pub fn installed_anywhere(
    models: &graft_registry::ModelRegistry,
    f: &ResolvedFile,
) -> Option<PathBuf> {
    f.sha256.as_ref()?;
    let entry = entry_of(f, Host::Web, "check", f.url.clone(), false, None);
    models.installed(&entry).map(|e| e.path)
}

/// The registry downloader's view of one file (a one-file "declared" model with an explicit URL).
fn entry_of(
    f: &ResolvedFile,
    host: Host,
    title: &str,
    url: String,
    gated: bool,
    license: Option<graft_types::LicenseInfo>,
) -> DeclaredEntry {
    let sha = Sha256::new(f.sha256.clone().unwrap_or_default());
    let id: String = f
        .name
        .to_ascii_lowercase()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let model = DeclaredModel {
        id,
        title: title.to_owned(),
        description: String::new(),
        kind: ModelKind::new(&f.folder),
        arch: None,
        also: Vec::new(),
        needs: Vec::new(),
        folder: false,
        required: false,
        source: ModelDownloadSource::Url {},
        files: vec![DeclaredFile {
            path: f.name.clone(),
            size: f.size,
            sha256: sha.clone(),
            url: Some(url),
        }],
        license,
        gated,
    };
    DeclaredEntry {
        plugin: PluginName::new(host.label()),
        model,
        digest: sha,
        name: f.relative(),
    }
}

/// The link with the Civitai key added (Civitai takes it as a `token` query parameter; error texts
/// drop the query).
fn keyed_url(f: &ResolvedFile, host: Host, auth: &Auth) -> String {
    match (&auth.civitai_key, host) {
        (Some(key), Host::Civitai) if f.url.starts_with("https://civitai.com/") => {
            let sep = if f.url.contains('?') { '&' } else { '?' };
            format!("{}{sep}token={key}", f.url)
        }
        _ => f.url.clone(),
    }
}

#[cfg(test)]
mod tests;

/// Downloads every file of `model` that is not in place yet. Progress uses `plugin` = the host label
/// and `model` = `model.key`; bytes and file numbers count over all files.
pub fn install(
    model: &ResolvedModel,
    models_dir: &Path,
    auth: &Auth,
    net: &NetworkSettings,
    cancel: &AtomicBool,
    progress: &(dyn Fn(DownloadProgress) + Sync),
) -> Result<Vec<InstalledFile>, DownloadError> {
    let total = model.total_bytes();
    let files = model.files.len();
    let report = |state,
                  file: Option<String>,
                  index: usize,
                  done: u64,
                  rate: u64,
                  message: Option<String>| {
        progress(DownloadProgress {
            plugin: model.host.label().to_owned(),
            model: model.key.clone(),
            title: model.title.clone(),
            state,
            file,
            file_index: index,
            files,
            done_bytes: done,
            total_bytes: total,
            bytes_per_sec: rate,
            message,
        })
    };
    let fail = |e: DownloadError| {
        let state = if e.kind == ErrorKind::Cancelled {
            DownloadState::Cancelled
        } else {
            DownloadState::Failed
        };
        report(state, None, 0, 0, 0, Some(e.message.clone()));
        e
    };
    if net.offline {
        return Err(fail(offline_error()));
    }
    report(DownloadState::Checking, None, 0, 0, 0, None);
    let need: u64 = model
        .files
        .iter()
        .filter(|f| !in_place(f, models_dir))
        .map(|f| f.size)
        .sum();
    let probe = models_dir
        .ancestors()
        .find(|p| p.exists())
        .unwrap_or(models_dir);
    if let Some(free) = free_bytes(probe)
        && free < need + DISK_MARGIN
    {
        return Err(fail(DownloadError::new(
            ErrorKind::DiskFull,
            format!(
                "{} needs {} free on the model folder's drive, {} is free; free some space and retry",
                model.title,
                size_label(need + DISK_MARGIN),
                size_label(free)
            ),
        )));
    }
    let mut out = Vec::new();
    let mut before = 0u64;
    for (i, f) in model.files.iter().enumerate() {
        let dest = destination(f, models_dir);
        let url = keyed_url(f, model.host, auth);
        let sub = |p: DownloadProgress| {
            // The per-file downloader says Done after each file; only the last one ends the install.
            let state = match p.state {
                DownloadState::Done | DownloadState::Installing if i + 1 < files => {
                    DownloadState::Downloading
                }
                s => s,
            };
            if matches!(state, DownloadState::Failed | DownloadState::Cancelled) {
                return; // reported once, below
            }
            report(
                state,
                Some(f.name.clone()),
                i,
                before + p.done_bytes,
                p.bytes_per_sec,
                p.message,
            );
        };
        let result = match (&f.sha256, f.size) {
            (Some(sha), size) if size > 0 => {
                let token = (model.host == Host::HuggingFace && model.gated)
                    .then_some(auth.hf_token.as_deref())
                    .flatten();
                let entry = entry_of(
                    f,
                    model.host,
                    &model.title,
                    url,
                    model.gated,
                    model.license.clone(),
                );
                // The registry counts this file only; `sub` adds the files before it.
                download::download(&entry, models_dir, token, cancel, &sub).map(|path| {
                    InstalledFile {
                        path,
                        sha256: sha.clone(),
                        fresh: true,
                    }
                })
            }
            _ => plain::fetch(
                &url,
                &dest,
                f.size,
                f.sha256.as_deref(),
                cancel,
                &|done, rate, note| {
                    report(
                        DownloadState::Downloading,
                        Some(f.name.clone()),
                        i,
                        before + done,
                        rate,
                        note,
                    )
                },
            )
            .map(|sha256| InstalledFile {
                path: dest.clone(),
                sha256,
                fresh: true,
            }),
        };
        match result {
            Ok(file) => {
                if let Some(origin) = &f.origin {
                    crate::sources::origins::record(&file.sha256, origin);
                }
                out.push(file)
            }
            Err(e) => {
                let e = match e.kind {
                    ErrorKind::Unauthorized if model.host == Host::Civitai => DownloadError::new(
                        ErrorKind::Unauthorized,
                        format!(
                            "{}: Civitai wants you signed in for this download: add your Civitai API key under Preferences > Models, then retry",
                            model.title
                        ),
                    ),
                    ErrorKind::Unauthorized if model.host == Host::HuggingFace => {
                        DownloadError::new(
                            ErrorKind::Unauthorized,
                            format!(
                                "{} is gated: accept its terms on {}, then save a Hugging Face token under Preferences > Models and retry",
                                model.title,
                                model.page.clone().unwrap_or_else(|| "its page".into())
                            ),
                        )
                    }
                    _ => e,
                };
                return Err(fail(e));
            }
        }
        before += f.size;
    }
    report(DownloadState::Done, None, files, total, 0, None);
    Ok(out)
}

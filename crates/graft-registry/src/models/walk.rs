//! Finding model files and model folders under the configured roots. Read-only: hidden entries
//! (`.cache`, download locks, unfinished downloads) are skipped, symlinks are followed once per target so
//! a loop cannot trap the walk.
//!
//! A model folder is a folder (not a root) with a `config.json` or `model_index.json` and at least one
//! weights file at any depth: a Hugging Face or diffusers-style repo. It is listed as a whole (its files
//! are still listed one by one too); a sub-model folder inside one (`text_encoder/`) is part of it.

use super::{FileFormat, ModelRoot};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const MAX_DEPTH: usize = 24;
/// Files listed for one model folder at most (a larger tree is not a model folder).
const MAX_FOLDER_FILES: usize = 20_000;

/// One file of a model folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderFile {
    /// Relative to the folder, `/` separators.
    pub rel: String,
    pub size: u64,
    pub mtime_ns: u128,
}

#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub root: usize,
    pub path: PathBuf,
    pub relative: PathBuf,
    /// For a folder: the sum of its files' sizes.
    pub size: u64,
    /// For a folder: the newest file's modification time.
    pub mtime_ns: u128,
    pub format: FileFormat,
    /// The files of a model folder (`format == Folder`), sorted by path.
    pub files: Vec<FolderFile>,
}

impl Candidate {
    /// Friendly name: root-relative path with forward slashes on every platform.
    pub fn name(&self) -> String {
        self.relative.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/")
    }
}

/// Modification time in nanoseconds since the epoch (0 when the platform cannot say).
pub fn mtime_ns(meta: &fs::Metadata) -> u128 {
    meta.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos())
}

/// The (size, mtime) stamp the hash cache is keyed on; for a folder the total size and newest file.
pub fn stamp(path: &Path) -> Option<(u64, u128)> {
    let meta = fs::metadata(path).ok()?;
    if meta.is_dir() {
        let files = folder_files(path)?;
        return Some(folder_stamp(&files));
    }
    Some((meta.len(), mtime_ns(&meta)))
}

pub(crate) fn folder_stamp(files: &[FolderFile]) -> (u64, u128) {
    (files.iter().map(|f| f.size).sum(), files.iter().map(|f| f.mtime_ns).max().unwrap_or(0))
}

/// True when `dir` looks like the top of a model repo.
pub(crate) fn is_model_folder(dir: &Path) -> bool {
    dir.join("config.json").is_file() || dir.join("model_index.json").is_file()
}

/// Every non-hidden file below `dir`, sorted by relative path; `None` when the tree is too large.
pub fn folder_files(dir: &Path) -> Option<Vec<FolderFile>> {
    fn go(dir: &Path, rel: &str, depth: usize, seen: &mut HashSet<PathBuf>, out: &mut Vec<FolderFile>) -> bool {
        let Ok(read) = fs::read_dir(dir) else { return true };
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') {
                continue;
            }
            let path = entry.path();
            let Ok(meta) = fs::metadata(&path) else { continue };
            let r = if rel.is_empty() { name.clone() } else { format!("{rel}/{name}") };
            if meta.is_dir() {
                let fresh = fs::canonicalize(&path).is_ok_and(|c| seen.insert(c));
                if fresh && depth < MAX_DEPTH && !go(&path, &r, depth + 1, seen, out) {
                    return false;
                }
            } else if meta.is_file() {
                out.push(FolderFile { rel: r, size: meta.len(), mtime_ns: mtime_ns(&meta) });
                if out.len() > MAX_FOLDER_FILES {
                    return false;
                }
            }
        }
        true
    }
    let mut out = Vec::new();
    let mut seen: HashSet<PathBuf> = fs::canonicalize(dir).into_iter().collect();
    if !go(dir, "", 0, &mut seen, &mut out) {
        return None;
    }
    out.sort_by(|a, b| a.rel.cmp(&b.rel));
    Some(out)
}

pub fn collect(roots: &[ModelRoot]) -> Vec<Candidate> {
    let mut out = Vec::new();
    for (i, root) in roots.iter().enumerate() {
        let mut seen = HashSet::new();
        if let Ok(canon) = fs::canonicalize(&root.path) {
            seen.insert(canon);
        }
        walk(&root.path, Path::new(""), i, 0, false, &mut seen, &mut out);
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

fn walk(dir: &Path, relative: &Path, root: usize, depth: usize, in_model: bool, seen: &mut HashSet<PathBuf>, out: &mut Vec<Candidate>) {
    let Ok(read) = fs::read_dir(dir) else { return };
    for entry in read.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else { continue };
        let rel = relative.join(&name);
        if meta.is_dir() {
            let fresh = fs::canonicalize(&path).is_ok_and(|c| seen.insert(c));
            if !fresh || depth >= MAX_DEPTH {
                continue;
            }
            let mut model = in_model;
            if !in_model && is_model_folder(&path) {
                if let Some(files) = folder_files(&path).filter(|f| f.iter().any(|f| is_weights(&f.rel))) {
                    let (size, mtime_ns) = folder_stamp(&files);
                    out.push(Candidate { root, path: path.clone(), relative: rel.clone(), size, mtime_ns, format: FileFormat::Folder, files });
                    model = true;
                }
            }
            walk(&path, &rel, root, depth + 1, model, seen, out);
        } else if meta.is_file() {
            let Some(format) = path.extension().and_then(|e| e.to_str()).and_then(FileFormat::from_extension) else { continue };
            let mtime_ns = mtime_ns(&meta);
            out.push(Candidate { root, path, relative: rel, size: meta.len(), mtime_ns, format, files: Vec::new() });
        }
    }
}

/// A weights file by its extension (what makes a folder with a config a model folder).
pub(crate) fn is_weights(rel: &str) -> bool {
    Path::new(rel).extension().and_then(|e| e.to_str()).and_then(FileFormat::from_extension).is_some_and(|f| !matches!(f, FileFormat::Cube))
}

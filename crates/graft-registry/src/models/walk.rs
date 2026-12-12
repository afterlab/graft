//! Finding model files under the configured roots. Read-only: hidden entries (`.cache`, download
//! locks) are skipped, symlinks are followed once per target so a loop cannot trap the walk.

use super::{FileFormat, ModelRoot};
use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};

const MAX_DEPTH: usize = 24;

#[derive(Clone, Debug)]
pub struct Candidate {
    pub root: usize,
    pub path: PathBuf,
    pub relative: PathBuf,
    pub size: u64,
    pub mtime_ns: u128,
    pub format: FileFormat,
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

/// The (size, mtime) stamp the hash cache is keyed on.
pub fn stamp(path: &Path) -> Option<(u64, u128)> {
    let meta = fs::metadata(path).ok()?;
    Some((meta.len(), mtime_ns(&meta)))
}

pub fn collect(roots: &[ModelRoot]) -> Vec<Candidate> {
    let mut out = Vec::new();
    for (i, root) in roots.iter().enumerate() {
        let mut seen = HashSet::new();
        if let Ok(canon) = fs::canonicalize(&root.path) {
            seen.insert(canon);
        }
        walk(&root.path, Path::new(""), i, 0, &mut seen, &mut out);
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

fn walk(dir: &Path, relative: &Path, root: usize, depth: usize, seen: &mut HashSet<PathBuf>, out: &mut Vec<Candidate>) {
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
            if fresh && depth < MAX_DEPTH {
                walk(&path, &rel, root, depth + 1, seen, out);
            }
        } else if meta.is_file() {
            let Some(format) = path.extension().and_then(|e| e.to_str()).and_then(FileFormat::from_extension) else { continue };
            let mtime_ns = mtime_ns(&meta);
            out.push(Candidate { root, path, relative: rel, size: meta.len(), mtime_ns, format });
        }
    }
}

//! The numbers the Manage panel shows, from the registry's entries: files with the same SHA-256 and
//! the disk use per model folder. Pure functions over `ModelEntry`, no file access.

use graft_registry::ModelEntry;
use std::path::{Path, PathBuf};

/// Files (or model folders) with one SHA-256: keep one, the rest are wasted space.
#[derive(Clone, Debug, PartialEq)]
pub struct DupGroup {
    pub sha256: String,
    pub size: u64,
    /// Sorted by path; at least two.
    pub files: Vec<PathBuf>,
}

impl DupGroup {
    /// Bytes freed by keeping one copy.
    pub fn wasted(&self) -> u64 {
        self.size * (self.files.len() as u64 - 1)
    }
}

/// Entries that are the files of a model folder the registry shows as one model: deleting one of
/// them would break that model, and their bytes are counted in the folder.
pub fn inside_folder(e: &ModelEntry, entries: &[ModelEntry]) -> bool {
    !e.is_folder()
        && entries.iter().any(|f| {
            f.is_folder() && f.detected.unsupported.is_none() && e.path.starts_with(&f.path)
        })
}

/// Groups of two or more with the same hash, the largest waste first. A folder no rule recognises is
/// not a model, and the files inside a recognised model folder are not listed on their own.
pub fn duplicates(entries: &[ModelEntry]) -> Vec<DupGroup> {
    let mut groups: Vec<DupGroup> = Vec::new();
    for e in entries {
        if (e.is_folder() && e.detected.unsupported.is_some()) || inside_folder(e, entries) {
            continue;
        }
        let Some(sha) = e.sha256.as_ref().map(|s| s.as_str().to_owned()) else {
            continue;
        };
        match groups
            .iter_mut()
            .find(|g| g.sha256 == sha && g.size == e.size)
        {
            Some(g) => g.files.push(e.path.clone()),
            None => groups.push(DupGroup {
                sha256: sha,
                size: e.size,
                files: vec![e.path.clone()],
            }),
        }
    }
    groups.retain(|g| g.files.len() > 1);
    for g in &mut groups {
        g.files.sort();
    }
    groups.sort_by(|a, b| b.wasted().cmp(&a.wasted()).then(a.sha256.cmp(&b.sha256)));
    groups
}

/// What one model folder (the root itself or a first-level folder in it) holds.
#[derive(Clone, Debug, PartialEq)]
pub struct FolderUse {
    pub name: String,
    pub bytes: u64,
    pub files: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RootUse {
    pub root: PathBuf,
    pub bytes: u64,
    pub files: usize,
    /// Largest first; files directly in the root are listed as "(top level)".
    pub folders: Vec<FolderUse>,
}

/// Disk use of the models the registry knows, per root and per first-level folder of it. A file counts
/// under the deepest root that holds it.
pub fn usage(roots: &[PathBuf], entries: &[ModelEntry]) -> Vec<RootUse> {
    let mut out: Vec<RootUse> = roots
        .iter()
        .map(|r| RootUse {
            root: r.clone(),
            bytes: 0,
            files: 0,
            folders: Vec::new(),
        })
        .collect();
    for e in entries {
        if (e.is_folder() && e.detected.unsupported.is_some()) || inside_folder(e, entries) {
            continue;
        }
        let Some(ix) = (0..roots.len())
            .filter(|&i| e.path.starts_with(&roots[i]))
            .max_by_key(|&i| roots[i].components().count())
        else {
            continue;
        };
        let name = first_folder(&roots[ix], &e.path);
        let r = &mut out[ix];
        r.bytes += e.size;
        r.files += 1;
        match r.folders.iter_mut().find(|f| f.name == name) {
            Some(f) => {
                f.bytes += e.size;
                f.files += 1;
            }
            None => r.folders.push(FolderUse {
                name,
                bytes: e.size,
                files: 1,
            }),
        }
    }
    for r in &mut out {
        r.folders
            .sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.name.cmp(&b.name)));
    }
    out
}

fn first_folder(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    let mut parts = rel.components();
    match (parts.next(), parts.next()) {
        (Some(first), Some(_)) => first.as_os_str().to_string_lossy().into_owned(),
        _ => "(top level)".to_owned(),
    }
}

/// Sidecar files that belong to a model file: the notes, Civitai info and preview Graft, A1111 and
/// Forge keep beside it (`<stem>.json`, `<stem>.civitai.info`, `<stem>.metadata.json`, `<stem>.preview.<img>`,
/// `<stem>.<img>`). Empty when another indexed model shares the stem (`a.safetensors` and `a.ckpt`).
pub fn sidecars(model: &Path, entries: &[ModelEntry]) -> Vec<PathBuf> {
    let (Some(dir), Some(stem)) = (model.parent(), model.file_stem().and_then(|s| s.to_str()))
    else {
        return Vec::new();
    };
    if entries.iter().any(|e| {
        e.path != model
            && e.path.parent() == Some(dir)
            && e.path.file_stem().and_then(|s| s.to_str()) == Some(stem)
    }) {
        return Vec::new();
    }
    const IMG: [&str; 4] = ["png", "jpg", "jpeg", "webp"];
    let mut out = Vec::new();
    let Ok(read) = std::fs::read_dir(dir) else {
        return out;
    };
    for f in read.flatten() {
        let name = f.file_name().to_string_lossy().into_owned();
        let Some(rest) = name.strip_prefix(stem).and_then(|r| r.strip_prefix('.')) else {
            continue;
        };
        let rest = rest.to_ascii_lowercase();
        let is_sidecar = matches!(rest.as_str(), "json" | "civitai.info" | "metadata.json")
            || IMG.contains(&rest.as_str())
            || rest
                .strip_prefix("preview.")
                .is_some_and(|x| IMG.contains(&x));
        if is_sidecar && f.path().is_file() && f.path() != model {
            out.push(f.path());
        }
    }
    out.sort();
    out
}

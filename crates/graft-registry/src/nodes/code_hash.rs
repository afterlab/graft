//! The SDK's `code_hash` of a plugin, recomputed by the host: sha256 over the `*.py` files under
//! `<plugin>/src` (sorted by path; relative POSIX path, NUL, bytes, NUL each). A manifest whose
//! `code_hash` differs from this was built from other code than what is on disk now.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub fn python_code_hash(plugin_root: &Path) -> Option<String> {
    let src = plugin_root.join("src");
    if !src.is_dir() {
        return None;
    }
    let mut files = Vec::new();
    walk(&src, &mut files);
    files.sort();
    let mut h = Sha256::new();
    for f in files {
        let rel = f.strip_prefix(&src).ok()?;
        let key = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        h.update(key.as_bytes());
        h.update([0]);
        h.update(std::fs::read(&f).ok()?);
        h.update([0]);
    }
    Some(format!("{:x}", h.finalize()))
}

/// True when `pyproject.toml` changed after the manifest was built (its modification time is more
/// than two seconds past the manifest's): its `[tool.graft]` table (environment group, model rules,
/// declared models, labels) feeds the manifest but not the `code_hash`. The slack keeps files that
/// were copied or checked out together from looking changed.
pub fn pyproject_newer(plugin_root: &Path) -> bool {
    pyproject_newer_than(plugin_root, &plugin_root.join(super::MANIFEST_FILE))
}

/// [`pyproject_newer`] against the manifest file `manifest` (a rebuilt copy kept outside the folder).
pub fn pyproject_newer_than(plugin_root: &Path, manifest: &Path) -> bool {
    let modified = |path: &Path| std::fs::metadata(path).and_then(|m| m.modified()).ok();
    match (
        modified(&plugin_root.join("pyproject.toml")),
        modified(manifest),
    ) {
        (Some(project), Some(manifest)) => project
            .duration_since(manifest)
            .is_ok_and(|d| d > std::time::Duration::from_secs(2)),
        _ => false,
    }
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(read) = std::fs::read_dir(dir) else {
        return;
    };
    for e in read.flatten() {
        let path = e.path();
        if path.file_name().is_some_and(|n| n == "__pycache__") {
            continue;
        }
        match e.file_type() {
            Ok(t) if t.is_dir() => walk(&path, out),
            Ok(_) if path.extension().is_some_and(|x| x == "py") => out.push(path),
            _ => {}
        }
    }
}

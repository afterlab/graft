//! Where Graft's Python side lives: the `graft-sdk` and `graft-worker` projects and the built-in
//! plugin packs (`python/` and `python/plugins` of a checkout). The packs and the Python root come
//! from this one lookup, so they never disagree, and it never depends on the working directory.

use std::path::{Path, PathBuf};

/// The folders searched for the Python root, in order: `GRAFT_PYTHON_ROOT` (alone, when set);
/// `python` beside the executable; `../share/graft/python` (an installed layout); `python` in a
/// folder above the executable; the checkout the binary was built from, when it still exists.
pub fn python_root_candidates() -> Vec<PathBuf> {
    if let Some(root) = std::env::var_os("GRAFT_PYTHON_ROOT").filter(|v| !v.is_empty()) {
        return vec![PathBuf::from(root)];
    }
    let mut candidates = Vec::new();
    let exe_dir = std::env::current_exe()
        .ok()
        // Plain form, not `\\?\C:\…`: the python root ends up in every generated pyproject.toml (uv
        // editable sources) and so in Python's own paths.
        .map(|p| graft_types::fs_util::canonicalize(&p).unwrap_or(p))
        .and_then(|p| p.parent().map(Path::to_path_buf));
    if let Some(dir) = &exe_dir {
        candidates.push(dir.join("python"));
        if let Some(parent) = dir.parent() {
            candidates.push(parent.join("share/graft/python"));
        }
        candidates.extend(dir.ancestors().skip(1).map(|a| a.join("python")));
    }
    // crates/graft-workers → the checkout.
    if let Some(checkout) = Path::new(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2) {
        candidates.push(checkout.join("python"));
    }
    candidates
}

/// The first candidate that holds the `graft-worker` project, canonicalized.
pub fn find_python_root() -> Option<PathBuf> {
    python_root_candidates()
        .into_iter()
        .find(|d| d.join("graft-worker").is_dir())
        .map(|d| graft_types::fs_util::canonicalize(&d).unwrap_or(d))
}

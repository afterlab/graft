//! Project folders: a folder with a `graft-project.json` is a project. A workflow saved in it (or in a folder
//! below it) writes its outputs to `<project>/outputs`. The list of known projects is a small JSON file in the
//! UI data folder.

use std::{
    fs,
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};

/// The marker file at a project's root.
pub const FILE: &str = "graft-project.json";

/// The outputs folder inside a project.
pub const OUTPUTS: &str = "outputs";

/// How many folders above a workflow are searched for the marker.
const DEPTH: usize = 4;

/// The registry file is read only up to this size.
const MAX_BYTES: u64 = 1 << 20;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Project {
    pub name: String,
    #[serde(skip)]
    pub path: PathBuf,
}

/// The project root a workflow folder belongs to: the folder itself or the nearest of up to four parents
/// holding the marker.
pub fn root_of(dir: &Path) -> Option<PathBuf> {
    dir.ancestors()
        .take(DEPTH + 1)
        .find(|d| d.join(FILE).is_file())
        .map(Path::to_path_buf)
}

/// Where the outputs of a workflow in `dir` go, when `dir` is inside a project.
pub fn outputs_dir(dir: &Path) -> Option<PathBuf> {
    root_of(dir).map(|r| r.join(OUTPUTS))
}

/// The project at `root` (its marker's name, else the folder name).
pub fn read(root: &Path) -> Option<Project> {
    let text = fs::read_to_string(root.join(FILE)).ok()?;
    let mut p: Project = serde_json::from_str(&text).unwrap_or(Project {
        name: String::new(),
        path: PathBuf::new(),
    });
    if p.name.trim().is_empty() {
        p.name = root.file_name()?.to_string_lossy().into_owned();
    }
    p.path = root.to_path_buf();
    Some(p)
}

/// Makes `root` a project (creating the folder and its outputs folder, keeping an existing marker).
pub fn create(root: &Path, name: &str) -> std::io::Result<Project> {
    fs::create_dir_all(root.join(OUTPUTS))?;
    if !root.join(FILE).is_file() {
        let name = if name.trim().is_empty() {
            root.file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
        } else {
            name.trim().to_owned()
        };
        let body = serde_json::to_vec_pretty(&Project {
            name,
            path: PathBuf::new(),
        })?;
        graft_types::fs_util::write_atomic(&root.join(FILE), &body)?;
    }
    read(root).ok_or_else(|| std::io::Error::other("project file unreadable"))
}

/// The registered project folders (those that still hold the marker), in registration order.
pub fn registered(ui_dir: &Path) -> Vec<Project> {
    let path = ui_dir.join("projects.json");
    let Ok(meta) = fs::metadata(&path) else {
        return Vec::new();
    };
    if meta.len() > MAX_BYTES {
        return Vec::new();
    }
    let list: Vec<PathBuf> = fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    list.iter().filter_map(|p| read(p)).collect()
}

/// Adds `root` to the registered list (once, newest first).
pub fn register(ui_dir: &Path, root: &Path) -> std::io::Result<()> {
    let root = graft_types::docfile::canonical(root);
    let mut list: Vec<PathBuf> = registered(ui_dir).into_iter().map(|p| p.path).collect();
    list.retain(|p| p != &root);
    list.insert(0, root);
    fs::create_dir_all(ui_dir)?;
    graft_types::fs_util::write_atomic(
        &ui_dir.join("projects.json"),
        &serde_json::to_vec_pretty(&list)?,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outputs_follow_the_marker() {
        let d = std::env::temp_dir().join(format!("graft-proj-{}", std::process::id()));
        let root = d.join("shoot");
        let p = create(&root, "Shoot").unwrap();
        assert_eq!(p.name, "Shoot");
        fs::create_dir_all(root.join("a/b")).unwrap();
        assert_eq!(outputs_dir(&root.join("a/b")), Some(root.join(OUTPUTS)));
        assert_eq!(outputs_dir(&d), None);
        register(&d.join("ui"), &root).unwrap();
        assert_eq!(registered(&d.join("ui")).len(), 1);
        fs::remove_dir_all(&d).ok();
    }
}

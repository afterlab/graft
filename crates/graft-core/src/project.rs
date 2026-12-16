//! Project folders: a folder with a `graft-project.json` is a project. A workflow saved in it (or in a folder
//! below it) writes its outputs to `<project>/outputs`. The folders opened in the Workflows panel, projects or
//! not, are a small JSON file in the UI data folder.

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

/// The folder keeps no outputs of its own any more: the marker goes, every other file stays.
pub fn unmark(root: &Path) -> std::io::Result<()> {
    graft_types::fs_util::remove_file(&root.join(FILE))
}

/// The opened folders that are projects (they hold the marker), in the order of [`opened`].
pub fn registered(ui_dir: &Path) -> Vec<Project> {
    opened(ui_dir).iter().filter_map(|p| read(p)).collect()
}

/// The folders opened in the Workflows panel that are there now, the newest first.
pub fn opened(ui_dir: &Path) -> Vec<PathBuf> {
    let mut list = listed(ui_dir);
    list.retain(|p| p.is_dir());
    list
}

fn listed(ui_dir: &Path) -> Vec<PathBuf> {
    let path = ui_dir.join("projects.json");
    let Ok(meta) = fs::metadata(&path) else {
        return Vec::new();
    };
    if meta.len() > MAX_BYTES {
        return Vec::new();
    }
    fs::read_to_string(&path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// Adds `root` to the opened folders (once, newest first).
pub fn register(ui_dir: &Path, root: &Path) -> std::io::Result<()> {
    let root = graft_types::docfile::canonical(root);
    let mut list = listed(ui_dir);
    list.retain(|p| p != &root);
    list.insert(0, root);
    store(ui_dir, &list)
}

/// Takes `root` off the opened folders. Nothing on disk changes, and the Outputs panel keeps listing what a
/// project saved.
pub fn forget(ui_dir: &Path, root: &Path) -> std::io::Result<()> {
    let mut list = listed(ui_dir);
    list.retain(|p| p != root);
    store(ui_dir, &list)?;
    match root.join(FILE).is_file() {
        true => crate::save_folders::remember(ui_dir, &root.join(OUTPUTS)),
        false => Ok(()),
    }
}

fn store(ui_dir: &Path, list: &[PathBuf]) -> std::io::Result<()> {
    fs::create_dir_all(ui_dir)?;
    graft_types::fs_util::write_atomic(
        &ui_dir.join("projects.json"),
        &serde_json::to_vec_pretty(list)?,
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

    #[test]
    fn any_folder_can_be_opened_and_forgotten() {
        let d = std::env::temp_dir().join(format!("graft-opened-{}", std::process::id()));
        let (ui, plain, shoot) = (d.join("ui"), d.join("plain"), d.join("shoot"));
        fs::create_dir_all(&plain).unwrap();
        let plain = graft_types::docfile::canonical(&plain);
        create(&shoot, "").unwrap();
        let shoot = graft_types::docfile::canonical(&shoot);
        for dir in [&plain, &shoot, &plain] {
            register(&ui, dir).unwrap();
        }
        assert_eq!(opened(&ui), [plain.clone(), shoot.clone()]);
        assert_eq!(registered(&ui).len(), 1, "only one of them is a project");
        forget(&ui, &shoot).unwrap();
        assert_eq!(opened(&ui), [plain]);
        assert!(shoot.join(FILE).is_file(), "nothing on disk changed");
        assert_eq!(crate::save_folders::remembered(&ui), [shoot.join(OUTPUTS)]);
        unmark(&shoot).unwrap();
        assert!(read(&shoot).is_none() && shoot.join(OUTPUTS).is_dir());
        fs::remove_dir_all(&d).ok();
    }
}

//! Recently opened graph files: a small JSON list next to the layout file.

use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    time::SystemTime,
};

/// The marker beside the list.
const NO_FIRST_PICTURE: &str = "no-first-picture";

/// Entries kept.
const KEEP: usize = 12;

/// Larger lists are not ours; the file is read only up to this size.
const MAX_BYTES: u64 = 1 << 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Recent {
    pub path: PathBuf,
    pub title: String,
    /// Seconds since the Unix epoch.
    pub opened: u64,
    /// The picture its last run made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture: Option<PathBuf>,
}

#[derive(Clone, Debug)]
pub struct RecentStore {
    path: PathBuf,
}

impl RecentStore {
    pub fn in_dir(dir: &Path) -> Self {
        Self { path: dir.join("recent.json") }
    }

    /// The files that are still there, newest first.
    pub fn load(&self) -> Vec<Recent> {
        self.all().into_iter().filter(|r| r.path.is_file()).take(KEEP).collect()
    }

    fn all(&self) -> Vec<Recent> {
        let Ok(meta) = fs::metadata(&self.path) else { return Vec::new() };
        if meta.len() > MAX_BYTES {
            return Vec::new();
        }
        let list: Vec<Recent> = fs::read_to_string(&self.path).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        plain_once(list)
    }

    /// A file or a folder went from one path to another: its entries follow. The answer is the list now.
    pub fn moved(&self, from: &Path, to: &Path) -> Vec<Recent> {
        let moved = crate::canvas::Move { from: from.into(), to: to.into() };
        let mut list = self.all();
        for r in &mut list {
            if let Some(new) = moved.of(&r.path) {
                r.path = new;
            }
        }
        if let Err(e) = self.write(&plain_once(list)) {
            tracing::warn!("could not write {}: {e}", self.path.display());
        }
        self.load()
    }

    /// Put `path` first (once) and write the list; a failed write only loses the history.
    pub fn push(&self, path: &Path, title: &str) -> Vec<Recent> {
        let path = graft_types::docfile::canonical(path);
        let path = path.as_path();
        let mut list = self.load();
        let picture = list.iter().find(|r| r.path == path).and_then(|r| r.picture.clone());
        list.retain(|r| r.path != path);
        let opened = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        list.insert(0, Recent { path: path.to_owned(), title: title.to_owned(), opened, picture });
        list.truncate(KEEP);
        if let Err(e) = self.write(&list) {
            tracing::warn!("could not write {}: {e}", self.path.display());
        }
        list
    }

    /// A run of the workflow at `path` made this picture.
    pub fn made(&self, path: &Path, picture: &Path) -> Vec<Recent> {
        let mut list = self.load();
        if let Some(r) = list.iter_mut().find(|r| r.path == path) {
            r.picture = Some(picture.to_owned());
            if let Err(e) = self.write(&list) {
                tracing::warn!("could not write {}: {e}", self.path.display());
            }
        }
        list
    }

    /// "Make your first picture" was put away.
    pub fn no_first_picture(&self) -> bool {
        self.path.with_file_name(NO_FIRST_PICTURE).exists()
    }

    pub fn hide_first_picture(&self) {
        let marker = self.path.with_file_name(NO_FIRST_PICTURE);
        if let Err(e) = std::fs::write(&marker, b"1") {
            tracing::warn!("could not write {}: {e}", marker.display());
        }
    }

    fn write(&self, list: &[Recent]) -> std::io::Result<()> {
        graft_types::fs_util::write_atomic(&self.path, &serde_json::to_vec_pretty(list)?)
    }
}

/// Each path in its plain form, once (the first, newest, entry wins). 0.1.0-alpha.1 stored Windows paths
/// as `\\?\C:\…`, `push` stores `C:\…`: both name the same file, which then showed up twice.
fn plain_once(list: Vec<Recent>) -> Vec<Recent> {
    let mut seen = std::collections::HashSet::new();
    list.into_iter()
        .map(|r| Recent { path: graft_types::fs_util::simplify(&r.path), ..r })
        .filter(|r| seen.insert(r.path.clone()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_alpha1_verbatim_path_and_its_plain_form_are_one_entry() {
        let entry = |path: &str, opened| Recent { path: PathBuf::from(path), title: "a".into(), opened, picture: None };
        let list = plain_once(vec![
            entry(r"C:\Users\me\a.graft", 3),
            entry(r"\\?\C:\Users\me\a.graft", 2),
            entry(r"\\?\C:\Users\me\b.graft", 1),
        ]);
        let paths: Vec<_> = list.iter().map(|r| (r.path.to_string_lossy().into_owned(), r.opened)).collect();
        assert_eq!(paths, [(r"C:\Users\me\a.graft".to_owned(), 3), (r"C:\Users\me\b.graft".to_owned(), 1)]);
    }
}

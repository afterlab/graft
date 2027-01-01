//! Which headings and folders of the panels (Workflows, Templates, Models, Queue) are folded, kept in `workflows.json` next to
//! the layout file. The file holds what the user changed; each panel says how the others start.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// The key of the recent files.
pub const RECENT: &str = "recent";

/// The key of a folder in the tree.
pub fn dir(path: &Path) -> String {
    format!("dir:{}", path.display())
}

#[derive(Clone, Debug, Default)]
pub struct Folds {
    open: BTreeMap<String, bool>,
    file: Option<PathBuf>,
}

impl Folds {
    /// The folds kept in `dir`; without one they last as long as the window.
    pub fn load(dir: Option<PathBuf>) -> Self {
        let file = dir.map(|d| d.join("workflows.json"));
        let open = file.as_deref().and_then(read).unwrap_or_default();
        Self { open, file }
    }

    /// Whether `key` is open; `start` is how it is until the user changes it.
    pub fn is_open(&self, key: &str, start: bool) -> bool {
        self.open.get(key).copied().unwrap_or(start)
    }

    pub fn set(&mut self, key: &str, open: bool) {
        // The other panel keeps its folds in the same file.
        if let Some(now) = self.file.as_deref().and_then(read) {
            self.open = now;
        }
        self.open.insert(key.to_owned(), open);
        if let Some(file) = &self.file
            && let Err(e) = write(file, &self.open)
        {
            tracing::warn!("could not write {}: {e}", file.display());
        }
    }
}

fn read(file: &Path) -> Option<BTreeMap<String, bool>> {
    serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()
}

fn write(file: &Path, open: &BTreeMap<String, bool>) -> std::io::Result<()> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    graft_types::fs_util::write_atomic(file, &serde_json::to_vec_pretty(open)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_is_kept_and_the_panels_share_the_file() {
        let dir = std::env::temp_dir().join(format!("graft-folds-{}", std::process::id()));
        let mut tree = Folds::load(Some(dir.clone()));
        let mut templates = Folds::load(Some(dir.clone()));
        assert!(tree.is_open(RECENT, true) && !templates.is_open("Wan", false));
        tree.set(RECENT, false);
        templates.set("Wan", true);
        let again = Folds::load(Some(dir.clone()));
        assert!(!again.is_open(RECENT, true) && again.is_open("Wan", false));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

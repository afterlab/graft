//! Which groups of the Workflows panel are folded, kept in `workflows.json` next to the layout file. The user's own
//! workflows and projects start open, the shipped groups folded; the file holds what the user changed.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// The key of the group of the user's own workflows.
pub const OWN: &str = "own";
/// What the key of a project's group starts with (its folder follows).
pub const PROJECT: &str = "project:";

#[derive(Debug, Default)]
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

    pub fn is_open(&self, group: &str) -> bool {
        let own = group == OWN || group.starts_with(PROJECT);
        self.open.get(group).copied().unwrap_or(own)
    }

    pub fn set(&mut self, group: &str, open: bool) {
        self.open.insert(group.to_owned(), open);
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
    fn own_work_starts_open_the_models_folded_and_a_change_is_kept() {
        let dir = std::env::temp_dir().join(format!("graft-folds-{}", std::process::id()));
        let mut folds = Folds::load(Some(dir.clone()));
        assert!(folds.is_open(OWN) && folds.is_open("project:/shoot"));
        assert!(!folds.is_open("Wan") && !folds.is_open("Technical Tests"));
        folds.set("Wan", true);
        folds.set(OWN, false);
        let mut again = Folds::load(Some(dir.clone()));
        assert!(again.is_open("Wan") && !again.is_open(OWN) && !again.is_open("SDXL"));
        again.set("Wan", false);
        assert!(!Folds::load(Some(dir.clone())).is_open("Wan"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

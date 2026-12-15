//! Which groups of the Workflows panel are folded, kept in `workflows.json` next to the layout file. Every
//! group starts open but the technical tests; the file lists the groups that differ from that.

use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

use super::families::TECHNICAL_TESTS;

#[derive(Debug, Default)]
pub struct Folds {
    flipped: BTreeSet<String>,
    file: Option<PathBuf>,
}

impl Folds {
    /// The folds kept in `dir`; without one they last as long as the window.
    pub fn load(dir: Option<PathBuf>) -> Self {
        let file = dir.map(|d| d.join("workflows.json"));
        let flipped = file.as_deref().and_then(read).unwrap_or_default();
        Self { flipped, file }
    }

    pub fn is_open(&self, group: &str) -> bool {
        (group != TECHNICAL_TESTS) != self.flipped.contains(group)
    }

    pub fn flip(&mut self, group: &str) {
        if !self.flipped.remove(group) {
            self.flipped.insert(group.to_owned());
        }
        if let Some(file) = &self.file
            && let Err(e) = write(file, &self.flipped)
        {
            tracing::warn!("could not write {}: {e}", file.display());
        }
    }
}

fn read(file: &Path) -> Option<BTreeSet<String>> {
    serde_json::from_str(&std::fs::read_to_string(file).ok()?).ok()
}

fn write(file: &Path, flipped: &BTreeSet<String>) -> std::io::Result<()> {
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir)?;
    }
    graft_types::fs_util::write_atomic(file, &serde_json::to_vec_pretty(flipped)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_tests_start_folded_and_a_change_is_kept() {
        let dir = std::env::temp_dir().join(format!("graft-folds-{}", std::process::id()));
        let mut folds = Folds::load(Some(dir.clone()));
        assert!(folds.is_open("Wan") && !folds.is_open(TECHNICAL_TESTS));
        folds.flip("Wan");
        folds.flip(TECHNICAL_TESTS);
        let mut again = Folds::load(Some(dir.clone()));
        assert!(!again.is_open("Wan") && again.is_open(TECHNICAL_TESTS));
        again.flip("Wan");
        assert!(Folds::load(Some(dir.clone())).is_open("Wan"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

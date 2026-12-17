//! The folders save nodes wrote into besides the outputs folder (their own folder inputs, sub-folders of a
//! prefix, the outputs folder before it was changed): a small JSON file in the UI data folder, read by the
//! Outputs panel.

use std::path::{Path, PathBuf};

const FILE: &str = "output-folders.json";
/// The folders kept, newest first.
const KEEP: usize = 50;

/// The remembered folders, newest first.
pub fn remembered(ui_dir: &Path) -> Vec<PathBuf> {
    std::fs::read_to_string(ui_dir.join(FILE))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

/// Puts `dir` first in the list.
pub(crate) fn remember(ui_dir: &Path, dir: &Path) -> std::io::Result<()> {
    let mut list = remembered(ui_dir);
    if list.first().is_some_and(|d| d == dir) {
        return Ok(());
    }
    list.retain(|d| d != dir);
    list.insert(0, dir.to_path_buf());
    list.truncate(KEEP);
    graft_types::fs_util::write_atomic(&ui_dir.join(FILE), &serde_json::to_vec_pretty(&list)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_newest_folder_is_first_and_listed_once() {
        let ui = std::env::temp_dir().join(format!("graft-save-folders-{}", std::process::id()));
        let (a, b) = (ui.join("a"), ui.join("b"));
        for dir in [&a, &b, &a] {
            remember(&ui, dir).unwrap();
        }
        assert_eq!(remembered(&ui), [a, b]);
        std::fs::remove_dir_all(&ui).unwrap();
    }
}

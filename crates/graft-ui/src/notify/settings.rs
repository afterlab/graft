//! The run options (notifications, keep awake, run on change), kept in `run-options.json` in the data folder.

use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub(crate) struct RunOptions {
    /// A short chime when the queue is done.
    pub sound: bool,
    /// An OS notification when the queue is done.
    pub notification: bool,
    /// Notify only while Graft is not the window in front.
    pub only_in_background: bool,
    /// Keep the computer from sleeping while a run goes.
    pub keep_awake: bool,
    /// Run the workflow again a moment after an edit.
    pub run_on_change: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            sound: true,
            notification: true,
            only_in_background: true,
            keep_awake: true,
            run_on_change: false,
        }
    }
}

static FILE: OnceLock<PathBuf> = OnceLock::new();
static STATE: Mutex<Option<RunOptions>> = Mutex::new(None);

/// Where the options are kept (called once at start-up).
pub(super) fn init() {
    let _ = FILE.set(crate::layout_store::resolve_data_dir(None).join("run-options.json"));
}

fn load() -> RunOptions {
    FILE.get()
        .and_then(|p| std::fs::read_to_string(p).ok())
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default()
}

pub(crate) fn get() -> RunOptions {
    STATE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(load)
        .clone()
}

/// Change the options and save them.
pub(crate) fn update(change: impl FnOnce(&mut RunOptions)) {
    let mut guard = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let options = guard.get_or_insert_with(load);
    change(options);
    let Some(path) = FILE.get() else { return };
    if let Err(e) = store(path, options) {
        tracing::warn!("could not save the run options: {e}");
    }
}

/// Replaces the file as a whole: a disk that is full leaves the old options, not half a file.
fn store(path: &Path, options: &RunOptions) -> std::io::Result<()> {
    graft_types::fs_util::write_atomic(path, &serde_json::to_vec_pretty(options)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writing over the file itself would empty it first: with no space left the options are then lost.
    #[test]
    fn the_run_options_are_replaced_as_a_whole() {
        let dir = std::env::temp_dir().join(format!("graft-run-options-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, old) = (dir.join("run-options.json"), dir.join("old"));
        std::fs::write(&path, "old").unwrap();
        std::fs::hard_link(&path, &old).unwrap();
        store(&path, &RunOptions::default()).unwrap();
        assert_eq!(std::fs::read_to_string(&old).unwrap(), "old");
        assert!(std::fs::read_to_string(&path).unwrap().contains("sound"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

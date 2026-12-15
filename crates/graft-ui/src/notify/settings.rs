//! The run options (notifications, keep awake, run on change), kept in `run-options.json` in the data folder.

use serde::{Deserialize, Serialize};
use std::{
    path::PathBuf,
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
    let written = serde_json::to_string_pretty(options)
        .map_err(|e| e.to_string())
        .and_then(|t| std::fs::write(path, t).map_err(|e| e.to_string()));
    if let Err(e) = written {
        tracing::warn!("could not save the run options: {e}");
    }
}

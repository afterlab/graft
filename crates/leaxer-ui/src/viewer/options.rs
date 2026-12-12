//! Start-up options for the output viewer. The app reads the outputs folder from the engine
//! configuration; the dev launchers (and the evidence runs) preset what the viewer opens and shows.

use std::{path::PathBuf, sync::Mutex};

use super::panel::ViewMode;

#[derive(Clone, Debug, Default)]
pub struct ViewerOptions {
    /// Outputs folder to list; defaults to the engine's, then `LEAXER_OUTPUT_DIR`.
    pub outputs_dir: Option<PathBuf>,
    /// Files opened in addition to the folder, as if opened with "Open".
    pub files: Vec<PathBuf>,
    /// Files delivered as if dropped on the window (the first one's embedded graph is restored).
    pub drops: Vec<PathBuf>,
    /// Gallery positions (0 = newest) to select as A and B once everything has loaded.
    pub select_a: Option<usize>,
    pub select_b: Option<usize>,
    pub mode: Option<ViewMode>,
    pub wipe: Option<f32>,
}

static OPTIONS: Mutex<Option<ViewerOptions>> = Mutex::new(None);

/// Preset the viewer for the next window (call before `run_with`). Replaces earlier presets.
pub fn configure(options: ViewerOptions) {
    *OPTIONS.lock().unwrap_or_else(|e| e.into_inner()) = Some(options);
}

pub(super) fn take() -> ViewerOptions {
    OPTIONS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default()
}

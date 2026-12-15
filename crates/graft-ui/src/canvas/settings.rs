//! Canvas settings kept between sessions: the wire style, whether the minimap shows and where the Run
//! widget sits, in a JSON file under the data directory (`ui/canvas.json`). An unreadable file gives
//! the defaults, never an error; writes are atomic.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::wires::WireStyle;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasSettings {
    #[serde(default)]
    pub wire_style: WireStyle,
    #[serde(default = "shown")]
    pub minimap: bool,
    /// Node, frame and reroute moves land on the dotted grid (Alt bypasses it while dragging). On by
    /// default. Frames land on the grid when created, fitted, grown or resized either way.
    #[serde(default = "on")]
    pub snap_to_grid: bool,
    /// The dotted grid shows (View > Show Grid).
    #[serde(default = "shown")]
    pub show_grid: bool,
    /// Where the floating Run widget sits (dragged there, or View > Run Widget Position).
    #[serde(default)]
    pub run_widget: super::run_dock::RunDock,
    /// Prompt fields offer completions for `embedding:`, `__bank__` wildcards and LoRA names.
    #[serde(default = "on")]
    pub prompt_complete: bool,
    /// A single click in the Workflows panel shows a workflow in the preview tab (off: it only selects).
    #[serde(default = "on")]
    pub preview_tabs: bool,
}

fn shown() -> bool {
    true
}

fn on() -> bool {
    true
}

impl Default for CanvasSettings {
    fn default() -> Self {
        Self { wire_style: WireStyle::default(), minimap: shown(), snap_to_grid: on(), show_grid: shown(), run_widget: Default::default(), prompt_complete: on(), preview_tabs: on() }
    }
}

/// `<data_dir>/ui/canvas.json`.
pub fn path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("ui").join("canvas.json")
}

pub fn load(path: Option<&Path>) -> CanvasSettings {
    let Some(text) = path.and_then(|p| std::fs::read_to_string(p).ok()) else { return CanvasSettings::default() };
    serde_json::from_str(&text).unwrap_or_else(|e| {
        tracing::warn!("ignoring unreadable canvas settings: {e}");
        CanvasSettings::default()
    })
}

pub fn save(path: &Path, settings: &CanvasSettings) -> std::io::Result<()> {
    graft_types::fs_util::write_atomic(path, &serde_json::to_vec_pretty(settings).map_err(std::io::Error::other)?)
}

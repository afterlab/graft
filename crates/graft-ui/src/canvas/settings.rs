//! Canvas settings kept between sessions: the wire style and whether the minimap shows, in a JSON
//! file under the data directory (`ui/canvas.json`). An unreadable file gives the defaults, never
//! an error; writes are atomic.

use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::wires::WireStyle;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanvasSettings {
    #[serde(default)]
    pub wire_style: WireStyle,
    #[serde(default = "shown")]
    pub minimap: bool,
    /// Node, frame and reroute moves land on the dotted grid (Alt bypasses it while dragging).
    #[serde(default)]
    pub snap_to_grid: bool,
    /// The dotted grid shows (View > Show Grid).
    #[serde(default = "shown")]
    pub show_grid: bool,
}

fn shown() -> bool {
    true
}

impl Default for CanvasSettings {
    fn default() -> Self {
        Self { wire_style: WireStyle::default(), minimap: shown(), snap_to_grid: false, show_grid: shown() }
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

/// Atomic write (temp file, then rename).
pub fn save(path: &Path, settings: &CanvasSettings) -> std::io::Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(settings).map_err(std::io::Error::other)?)?;
    std::fs::rename(&tmp, path)
}

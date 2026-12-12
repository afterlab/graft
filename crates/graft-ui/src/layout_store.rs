//! The persisted dock layout: one saved `DockAreaState` per arrangement (wide, medium), in a JSON
//! file under the data directory. A layout from another schema version is ignored, never an error.

use gpui_kit::component::dock::DockAreaState;
use graft_tokens::breakpoints::Breakpoint;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Bump when panel names or the arrangement structure change.
pub const LAYOUT_VERSION: usize = 3;

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SavedLayouts {
    #[serde(default)]
    pub version: usize,
    #[serde(default)]
    pub wide: Option<DockAreaState>,
    #[serde(default)]
    pub medium: Option<DockAreaState>,
}

impl SavedLayouts {
    /// The saved state for a breakpoint; the narrow layout has no docks to save.
    pub fn get(&self, bp: Breakpoint) -> Option<&DockAreaState> {
        match bp {
            Breakpoint::Wide => self.wide.as_ref(),
            Breakpoint::Medium => self.medium.as_ref(),
            Breakpoint::Narrow => None,
        }
    }

    pub fn set(&mut self, bp: Breakpoint, state: DockAreaState) {
        self.version = LAYOUT_VERSION;
        match bp {
            Breakpoint::Wide => self.wide = Some(state),
            Breakpoint::Medium => self.medium = Some(state),
            Breakpoint::Narrow => {}
        }
    }
}

/// Where the layout file lives.
#[derive(Clone, Debug)]
pub struct LayoutStore {
    path: PathBuf,
}

impl LayoutStore {
    /// `<data_dir>/ui/layout.json`.
    pub fn in_data_dir(data_dir: &Path) -> Self {
        Self { path: data_dir.join("ui").join("layout.json") }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> SavedLayouts {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return SavedLayouts::default();
        };
        match serde_json::from_str::<SavedLayouts>(&text) {
            Ok(saved) if saved.version == LAYOUT_VERSION => saved,
            Ok(_) => SavedLayouts::default(),
            Err(e) => {
                tracing::warn!("ignoring unreadable layout file {}: {e}", self.path.display());
                SavedLayouts::default()
            }
        }
    }

    /// Atomic write (temp file, then rename) so a crash never leaves a half-written layout.
    pub fn save(&self, saved: &SavedLayouts) -> std::io::Result<()> {
        let dir = self.path.parent().unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(dir)?;
        let tmp = self.path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(saved).map_err(std::io::Error::other)?)?;
        std::fs::rename(&tmp, &self.path)
    }

    pub fn reset(&self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// The data directory: an explicit one (the engine's config), else `GRAFT_DATA_DIR`, else the
/// platform default.
pub fn resolve_data_dir(explicit: Option<&Path>) -> PathBuf {
    if let Some(dir) = explicit {
        return dir.to_path_buf();
    }
    if let Some(dir) = graft_types::legacy::env_var_os("GRAFT_DATA_DIR") {
        return PathBuf::from(dir);
    }
    directories::ProjectDirs::from("", "", "graft")
        .map(|d| {
            // The same folder as the engine's default (local AppData on Windows).
            let dir = if cfg!(windows) { d.data_local_dir() } else { d.data_dir() };
            graft_types::legacy::old_sibling(dir).unwrap_or_else(|| dir.to_path_buf())
        })
        .unwrap_or_else(|| PathBuf::from(".graft-dev"))
}

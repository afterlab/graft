//! The persisted dock layout: one saved `DockAreaState` per arrangement (wide, medium), in a JSON
//! file under the data directory. A layout from another schema version is ignored, never an error.
//! Panel names saved before the rename (`leaxer.graph`, `leaxer.queue`, ...) are mapped to today's; a
//! layout that still names a panel this app does not have is dropped, so the default arrangement is
//! used instead of empty "Unnamed" panels.

use crate::panels::PanelKind;
use gpui_kit::component::dock::{DockAreaState, DockState, PanelState};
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
            Ok(saved) if saved.version == LAYOUT_VERSION => SavedLayouts {
                version: saved.version,
                wide: saved.wide.and_then(|s| self.usable(s, "wide")),
                medium: saved.medium.and_then(|s| self.usable(s, "medium")),
            },
            Ok(_) => SavedLayouts::default(),
            Err(e) => {
                tracing::warn!("ignoring unreadable layout file {}: {e}", self.path.display());
                SavedLayouts::default()
            }
        }
    }

    /// The saved arrangement with old panel names mapped, or `None` when a panel is still unknown.
    fn usable(&self, state: DockAreaState, which: &str) -> Option<DockAreaState> {
        let state = migrate(state);
        match unknown_panel(&state) {
            None => Some(state),
            Some(name) => {
                tracing::warn!("{}: the {which} layout names an unknown panel {name:?}; using the default layout", self.path.display());
                None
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

/// Container nodes of a saved dock tree; every other node is a panel named by [`PanelKind::name`].
const CONTAINERS: [&str; 2] = ["StackPanel", "TabPanel"];

/// Today's name for a panel name saved by an older build.
fn current_name(name: &str) -> String {
    match name.strip_prefix("leaxer.") {
        Some(rest) => format!("graft.{rest}"),
        None => name.to_owned(),
    }
}

fn migrate_panel(mut panel: PanelState) -> PanelState {
    panel.panel_name = current_name(&panel.panel_name);
    panel.children = panel.children.into_iter().map(migrate_panel).collect();
    panel
}

fn migrate_dock(dock: Option<DockState>) -> Option<DockState> {
    dock.map(|d| DockState::new(migrate_panel(d.panel().clone()), d.placement(), d.size(), d.open()))
}

/// Maps the panel names of a layout saved before the rename to today's names.
pub fn migrate(state: DockAreaState) -> DockAreaState {
    DockAreaState {
        version: state.version,
        center: migrate_panel(state.center),
        left_dock: migrate_dock(state.left_dock),
        right_dock: migrate_dock(state.right_dock),
        bottom_dock: migrate_dock(state.bottom_dock),
    }
}

fn unknown_in(panel: &PanelState) -> Option<String> {
    let name = panel.panel_name.as_str();
    if !CONTAINERS.contains(&name) && PanelKind::from_name(name).is_none() {
        return Some(name.to_owned());
    }
    panel.children.iter().find_map(unknown_in)
}

/// The first panel name in the layout that this app does not register, if any.
pub fn unknown_panel(state: &DockAreaState) -> Option<String> {
    let docks = [&state.left_dock, &state.right_dock, &state.bottom_dock];
    unknown_in(&state.center).or_else(|| docks.into_iter().flatten().find_map(|d| unknown_in(d.panel())))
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

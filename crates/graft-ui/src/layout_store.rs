//! The persisted window layout: one saved `DockAreaState` per window size class, in a JSON
//! file under the data directory. A layout from another schema version is ignored, never an error.
//! A layout that names a panel this app does not have is dropped, so the default arrangement is
//! used instead of empty "Unnamed" panels.

use crate::panels::PanelKind;
use gpui_kit::component::dock::{DockAreaState, DockState, PanelInfo, PanelState};
use graft_tokens::breakpoints::Breakpoint;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Bump when panel names or the arrangement structure change. 4: the sidebars hold Workflows, Frames and
/// Outputs, and the bottom panel the Queue and the Log. 5: Models is in the right sidebar, and Templates
/// takes the place of Frames. 6: the Assistant is in the right sidebar.
pub const LAYOUT_VERSION: usize = 6;

/// The oldest version whose regions are the same: its layouts only get the panels that are new.
const SAME_REGIONS: usize = 4;

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct SavedLayouts {
    #[serde(default)]
    pub version: usize,
    #[serde(default)]
    pub wide: Option<DockAreaState>,
    #[serde(default)]
    pub medium: Option<DockAreaState>,
    #[serde(default)]
    pub narrow: Option<DockAreaState>,
    /// The right sidebar has been open: it no longer opens by itself at an output.
    #[serde(default)]
    pub outputs_shown: bool,
}

impl SavedLayouts {
    /// The saved state for a breakpoint.
    pub fn get(&self, bp: Breakpoint) -> Option<&DockAreaState> {
        match bp {
            Breakpoint::Wide => self.wide.as_ref(),
            Breakpoint::Medium => self.medium.as_ref(),
            Breakpoint::Narrow => self.narrow.as_ref(),
        }
    }

    pub fn set(&mut self, bp: Breakpoint, state: DockAreaState) {
        self.version = LAYOUT_VERSION;
        match bp {
            Breakpoint::Wide => self.wide = Some(state),
            Breakpoint::Medium => self.medium = Some(state),
            Breakpoint::Narrow => self.narrow = Some(state),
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
        Self {
            path: data_dir.join("ui").join("layout.json"),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load(&self) -> SavedLayouts {
        let Ok(text) = std::fs::read_to_string(&self.path) else {
            return SavedLayouts::default();
        };
        match serde_json::from_str::<SavedLayouts>(&text) {
            Ok(saved) if (SAME_REGIONS..=LAYOUT_VERSION).contains(&saved.version) => {
                let read = |state: Option<DockAreaState>, which| {
                    let state = state?;
                    // The same when the assistant was turned on or off since.
                    let state = match saved.version == LAYOUT_VERSION && holds_its_panels(&state) {
                        true => state,
                        false => upgrade(state),
                    };
                    self.usable(state, which)
                };
                SavedLayouts {
                    version: LAYOUT_VERSION,
                    wide: read(saved.wide, "wide"),
                    medium: read(saved.medium, "medium"),
                    narrow: read(saved.narrow, "narrow"),
                    outputs_shown: saved.outputs_shown,
                }
            }
            Ok(_) => SavedLayouts::default(),
            Err(e) => {
                tracing::warn!(
                    "ignoring unreadable layout file {}: {e}",
                    self.path.display()
                );
                SavedLayouts::default()
            }
        }
    }

    /// The saved arrangement, or `None` when it names a panel this app does not have.
    fn usable(&self, state: DockAreaState, which: &str) -> Option<DockAreaState> {
        match unknown_panel(&state) {
            None => Some(state),
            Some(name) => {
                tracing::warn!(
                    "{}: the {which} layout names an unknown panel {name:?}; using the default layout",
                    self.path.display()
                );
                None
            }
        }
    }

    /// Atomic, so a crash never leaves a half-written layout.
    pub fn save(&self, saved: &SavedLayouts) -> std::io::Result<()> {
        graft_types::fs_util::write_atomic(
            &self.path,
            &serde_json::to_vec_pretty(saved).map_err(std::io::Error::other)?,
        )
    }

    pub fn reset(&self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// An older layout with the panels its regions hold now: sizes, what is open and the shown panel stay.
fn upgrade(mut state: DockAreaState) -> DockAreaState {
    state.version = Some(LAYOUT_VERSION);
    for dock in [
        &mut state.left_dock,
        &mut state.right_dock,
        &mut state.bottom_dock,
    ] {
        let Some(old) = dock.take() else { continue };
        let shown = shown_in(old.panel());
        let kinds: Vec<PanelKind> = PanelKind::of(old.placement()).collect();
        let active = kinds.iter().position(|k| Some(k.name()) == shown);
        let tabs = PanelState {
            panel_name: "TabPanel".into(),
            children: kinds.iter().map(|k| PanelState::new(k.name())).collect(),
            info: PanelInfo::tabs(active.unwrap_or(0)),
        };
        *dock = Some(DockState::new(
            tabs,
            old.placement(),
            old.size(),
            old.open(),
        ));
    }
    state
}

/// Whether each region of the layout has the panels it has now, no more and no less.
fn holds_its_panels(state: &DockAreaState) -> bool {
    fn names<'a>(panel: &'a PanelState, out: &mut Vec<&'a str>) {
        if !CONTAINERS.contains(&panel.panel_name.as_str()) {
            out.push(&panel.panel_name);
        }
        panel.children.iter().for_each(|p| names(p, out));
    }
    let docks = [&state.left_dock, &state.right_dock, &state.bottom_dock];
    docks.into_iter().flatten().all(|dock| {
        let mut there = Vec::new();
        names(dock.panel(), &mut there);
        let kinds: Vec<&str> = PanelKind::of(dock.placement())
            .map(PanelKind::name)
            .collect();
        there.len() == kinds.len() && kinds.iter().all(|k| there.contains(k))
    })
}

/// The name of the panel a region shows.
fn shown_in(panel: &PanelState) -> Option<&str> {
    match panel.info.active_index() {
        Some(ix) => panel.children.get(ix).map(|p| p.panel_name.as_str()),
        None => panel.children.iter().find_map(shown_in),
    }
}

/// Container nodes of a saved dock tree; every other node is a panel named by [`PanelKind::name`].
const CONTAINERS: [&str; 2] = ["StackPanel", "TabPanel"];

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
    unknown_in(&state.center).or_else(|| {
        docks
            .into_iter()
            .flatten()
            .find_map(|d| unknown_in(d.panel()))
    })
}

/// The data directory: an explicit one (the engine's), else the one the configuration names.
pub fn resolve_data_dir(explicit: Option<&Path>) -> PathBuf {
    explicit.map(Path::to_path_buf).unwrap_or_else(|| {
        graft_core::Config::load(Path::new("."))
            .unwrap_or_else(|_| graft_core::Config::defaults())
            .data_dir
    })
}

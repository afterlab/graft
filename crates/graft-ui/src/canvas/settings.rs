//! Canvas settings kept between sessions: the wire style, whether the minimap shows and where the Run
//! widget sits, in a JSON file under the data directory (`ui/canvas.json`). An unreadable file gives
//! the defaults, never an error; writes are atomic.

use graft_tokens::canvas::minimap;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use super::run_dock::RunDock;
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
    /// Wires show data on the move while a workflow runs (Preferences > Canvas).
    #[serde(default = "on")]
    pub living_wires: bool,
    /// Where the floating Run widget sits (dragged there, or View > Run Widget Position).
    #[serde(default)]
    pub run_widget: super::run_dock::RunDock,
    /// The Run widget shows (View > Run Widget, Preferences).
    #[serde(default = "shown")]
    pub run_widget_shown: bool,
    /// The corner the minimap and its controls box sit in (the controls on the outer side).
    #[serde(default = "corner")]
    pub minimap_place: super::run_dock::RunDock,
    /// The minimap card's width and its map's height (design px), as its corner was dragged.
    #[serde(default = "map_size")]
    pub minimap_size: [f32; 2],
    /// The bar with Snap, Fit and the zoom shows (alone in its corner when the minimap is off or has nothing to draw).
    #[serde(default = "shown")]
    pub controls_shown: bool,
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

fn corner() -> super::run_dock::RunDock {
    super::run_dock::RunDock::BottomRight
}

fn map_size() -> [f32; 2] {
    minimap::SIZE
}

fn on() -> bool {
    true
}

impl Default for CanvasSettings {
    fn default() -> Self {
        Self { wire_style: WireStyle::default(), minimap: shown(), snap_to_grid: on(), show_grid: shown(), living_wires: on(), run_widget: Default::default(), run_widget_shown: shown(), minimap_place: corner(), minimap_size: map_size(), controls_shown: shown(), prompt_complete: on(), preview_tabs: on() }
    }
}

/// Where the Run widget settles when its place is taken (the minimap group never moves by itself).
const RUN_PREFERENCE: [RunDock; 8] = [RunDock::Bottom, RunDock::Top, RunDock::Left, RunDock::Right, RunDock::BottomLeft, RunDock::BottomRight, RunDock::TopLeft, RunDock::TopRight];

/// The Run widget and the minimap group (the minimap and its controls box) share one placement system: the Run
/// widget takes any of eight places, the group one of the four corners, and a place one of them holds is not
/// offered to the other. The getters and setters here are what the View menu, dragging and Preferences use.
impl CanvasSettings {
    /// The place the Run widget holds (none while it is hidden).
    pub fn run_held(&self) -> Option<RunDock> {
        self.run_widget_shown.then_some(self.run_widget)
    }

    /// The corner the minimap group holds (none while both the minimap and its controls are hidden).
    pub fn group_held(&self) -> Option<RunDock> {
        (self.minimap || self.controls_shown).then_some(self.minimap_place)
    }

    pub fn run_place_offered(&self, place: RunDock) -> bool {
        self.group_held() != Some(place)
    }

    pub fn group_place_offered(&self, place: RunDock) -> bool {
        place.is_corner() && self.run_held() != Some(place)
    }

    /// Moves the Run widget; refused (false) for a place the minimap group holds.
    pub fn set_run_place(&mut self, place: RunDock) -> bool {
        let ok = self.run_place_offered(place);
        if ok {
            self.run_widget = place;
        }
        ok
    }

    /// Moves the minimap group; refused (false) for an edge or a corner the Run widget holds.
    pub fn set_group_place(&mut self, place: RunDock) -> bool {
        let ok = self.group_place_offered(place);
        if ok {
            self.minimap_place = place;
        }
        ok
    }

    pub fn set_run_shown(&mut self, on: bool) {
        self.run_widget_shown = on;
        self.settle();
    }

    pub fn set_minimap_shown(&mut self, on: bool) {
        self.minimap = on;
        self.settle();
    }

    pub fn set_controls_shown(&mut self, on: bool) {
        self.controls_shown = on;
        self.settle();
    }

    /// Makes the two places consistent: the group sits in a corner, and when both claim one the widget that was
    /// shown last (the one that is on and in the way) moves to a free place. Used after a switch and on load.
    pub fn settle(&mut self) {
        if !self.minimap_place.is_corner() {
            self.minimap_place = corner();
        }
        for (i, side) in self.minimap_size.iter_mut().enumerate() {
            *side = if side.is_finite() { side.round().clamp(minimap::MIN[i], minimap::MAX[i]) } else { minimap::SIZE[i] };
        }
        if self.run_held().is_some()
            && !self.run_place_offered(self.run_widget)
            && let Some(p) = RUN_PREFERENCE.into_iter().find(|p| self.run_place_offered(*p))
        {
            self.run_widget = p;
        }
    }
}

/// `<data_dir>/ui/canvas.json`.
pub fn path_in(data_dir: &Path) -> PathBuf {
    data_dir.join("ui").join("canvas.json")
}

pub fn load(path: Option<&Path>) -> CanvasSettings {
    let Some(text) = path.and_then(|p| std::fs::read_to_string(p).ok()) else { return CanvasSettings::default() };
    let mut s: CanvasSettings = serde_json::from_str(&text).unwrap_or_else(|e| {
        tracing::warn!("ignoring unreadable canvas settings: {e}");
        CanvasSettings::default()
    });
    s.settle();
    s
}

pub fn save(path: &Path, settings: &CanvasSettings) -> std::io::Result<()> {
    graft_types::fs_util::write_atomic(path, &serde_json::to_vec_pretty(settings).map_err(std::io::Error::other)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_place_one_widget_holds_is_not_offered_to_the_other() {
        let mut s = CanvasSettings::default();
        assert_eq!((s.run_widget, s.minimap_place), (RunDock::Bottom, RunDock::BottomRight));
        assert!(!s.run_place_offered(RunDock::BottomRight), "the minimap group holds it");
        assert!(!s.group_place_offered(RunDock::Bottom), "the minimap only goes to corners");
        assert!(s.group_place_offered(RunDock::TopLeft));
        assert!(!s.set_run_place(RunDock::BottomRight));
        assert_eq!(s.run_widget, RunDock::Bottom, "a refused move changes nothing");
        assert!(s.set_run_place(RunDock::Left));
        assert!(!s.set_group_place(RunDock::Right));
        assert!(s.set_group_place(RunDock::BottomLeft));
        assert!(s.set_group_place(RunDock::TopRight));
        assert!(s.set_run_place(RunDock::BottomRight), "the group left it");
        assert!(!s.set_group_place(RunDock::BottomRight), "the widget holds it now");
    }

    #[test]
    fn a_hidden_widget_holds_nothing() {
        let mut s = CanvasSettings::default();
        s.set_minimap_shown(false);
        assert!(!s.run_place_offered(RunDock::BottomRight), "the controls box still holds the corner");
        s.set_controls_shown(false);
        assert!(s.run_place_offered(RunDock::BottomRight));
        assert!(s.set_run_place(RunDock::TopLeft));
        assert!(!s.group_place_offered(RunDock::TopLeft));
        s.set_run_shown(false);
        assert!(s.group_place_offered(RunDock::TopLeft), "a hidden Run widget holds no corner");
        assert_eq!(s.run_held(), None);
    }

    #[test]
    fn switching_a_widget_on_moves_it_out_of_the_way() {
        let mut s = CanvasSettings::default();
        s.set_minimap_shown(false);
        s.set_controls_shown(false);
        assert!(s.set_run_place(RunDock::BottomRight));
        s.set_minimap_shown(true);
        assert_eq!(s.minimap_place, RunDock::BottomRight, "the minimap group keeps its corner");
        assert_ne!(s.run_widget, RunDock::BottomRight, "the Run widget gives way");
        // A hidden Run widget that sat in the group's corner comes back somewhere else.
        let mut s = CanvasSettings { run_widget_shown: false, run_widget: RunDock::BottomRight, ..Default::default() };
        s.set_run_shown(true);
        assert_ne!(s.run_widget, RunDock::BottomRight);
    }

    #[test]
    fn saved_layouts_with_both_in_one_corner_are_migrated() {
        let mut s: CanvasSettings = serde_json::from_str(r#"{"run_widget":"bottom_right","minimap":true}"#).unwrap();
        s.settle();
        assert_eq!(s.minimap_place, RunDock::BottomRight);
        assert_eq!(s.run_widget, RunDock::Bottom);
        // An old file has no new keys: everything shows, nothing overlaps.
        assert!(s.run_widget_shown && s.controls_shown && s.minimap);
        let mut s: CanvasSettings = serde_json::from_str(r#"{"minimap_place":"left"}"#).unwrap();
        s.settle();
        assert_eq!(s.minimap_place, RunDock::BottomRight, "the minimap is never on an edge");
        assert_eq!(s.minimap_size, minimap::SIZE);
        let mut s: CanvasSettings = serde_json::from_str(r#"{"minimap_size":[9000,3]}"#).unwrap();
        s.settle();
        assert_eq!(s.minimap_size, [minimap::MAX[0], minimap::MIN[1]], "a size outside the limits");
    }
}

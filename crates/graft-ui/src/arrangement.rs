//! The window's regions and how they start: the workspace (workflow tabs and canvas) in the middle, the
//! left sidebar (Workflows, Templates), the right sidebar (Outputs, Models, Assistant) and the bottom panel (Queue,
//! Log).
//! All three start closed; the right sidebar opens by itself once, at the first output, and the bottom
//! panel at the first job or log error.
//!
//! Opening a region builds it when the layout has none, so a toggle or a Window menu item never depends
//! on what a saved layout holds.

use gpui_kit::component::dock::{DockArea, DockLayout, DockPlacement, PaneRef, PanelId};
use gpui_kit::*;
use graft_tokens as tk;

use crate::panels::{PanelKind, PanelSet};
use crate::theme;

/// The regions around the workspace.
pub const REGIONS: [DockPlacement; 3] = [
    DockPlacement::Left,
    DockPlacement::Right,
    DockPlacement::Bottom,
];

/// A region's size before the user resizes it.
fn default_size(region: DockPlacement, window: &Window) -> Pixels {
    let view = window.viewport_size();
    let share = |length: Pixels, share: f32, min: f32, max: f32| {
        (length * share).clamp(theme::scaled(min), theme::scaled(max))
    };
    use tk::dock as d;
    match region {
        // A share of the window, so a short window keeps most of its height for the graph.
        DockPlacement::Bottom => share(
            view.height,
            d::BOTTOM_SHARE,
            d::BOTTOM_MIN_HEIGHT,
            d::BOTTOM_HEIGHT,
        ),
        // Pictures want room: a wide window gives them more of it.
        DockPlacement::Right => share(
            view.width,
            d::OUTPUTS_SHARE,
            d::SIDEBAR_WIDTH,
            d::OUTPUTS_WIDTH_MAX,
        ),
        _ => theme::scaled(d::SIDEBAR_WIDTH),
    }
}

/// Build a region with its own panels at its default size, open.
fn build(
    area: &mut DockArea,
    region: DockPlacement,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    let layout = PanelKind::of(region).fold(DockLayout::tabs(), |l, kind| {
        l.panel_view(panels.handle(kind), cx)
    });
    area.set_dock(region, layout, window, cx);
    let size = default_size(region, window);
    area.set_dock_size(region, size, window, cx);
    area.set_dock_collapsible(region, true, window, cx);
    if !area.is_dock_open(region) {
        area.toggle_dock(region, window, cx);
    }
}

/// Whether the region exists with every panel it should hold.
fn complete(area: &DockArea, region: DockPlacement, panels: &PanelSet) -> bool {
    area.has_dock(region)
        && PanelKind::of(region).all(|k| area.panel(PanelId::from(panels.entity_id(k))).is_some())
}

/// Open or close a region, building it first when the layout lacks it.
pub fn set_open(
    area: &mut DockArea,
    region: DockPlacement,
    open: bool,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    if open && !complete(area, region, panels) {
        build(area, region, panels, window, cx);
    } else if area.is_dock_open(region) != open {
        area.toggle_dock(region, window, cx);
    }
    fit(area, window, cx);
}

/// The panel a region has selected.
pub fn selected(area: &DockArea, region: DockPlacement, panels: &PanelSet) -> Option<PanelKind> {
    let mut found = None;
    area.layout(region)?.root().walk(&mut |node| {
        if let PaneRef::Tabs {
            panels: ids,
            active_ix,
        } = node.kind()
        {
            found = found.or(ids.get(active_ix).copied());
        }
    });
    PanelKind::of(region).find(|k| Some(PanelId::from(panels.entity_id(*k))) == found)
}

/// Open the region a panel lives in and show the panel.
pub fn show(
    area: &mut DockArea,
    kind: PanelKind,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    if let Some(region) = kind.home() {
        let new = !complete(area, region, panels);
        set_open(area, region, true, panels, window, cx);
        if new && kind == PanelKind::Assistant {
            // Text to read wants more width than a list of files.
            let size = default_size(region, window).max(theme::px_size(tk::Size::ChatPanelWidth));
            area.set_dock_size(region, size, window, cx);
            fit(area, window, cx);
        }
    }
    area.select_panel(PanelId::from(panels.entity_id(kind)), window, cx);
}

/// Replace everything in `area` with the default arrangement.
pub fn install_default(
    area: &mut DockArea,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    let center = DockLayout::tabs().panel_view(panels.handle(PanelKind::Graph), cx);
    area.set_center(center, window, cx);
    // A region is built when it first opens, so its default size fits the window as it is then.
    for region in REGIONS {
        area.remove_dock(region, window, cx);
    }
}

/// The widths both sidebars get in a window `width` wide: as asked, or shrunk in proportion until the
/// workspace keeps its smallest width.
fn fitted(width: f32, left: f32, right: f32) -> (f32, f32) {
    let room = (width - tk::dock::WORKSPACE_MIN).max(0.0);
    let total = left + right;
    if total <= room || total <= 0.0 {
        return (left, right);
    }
    let shrink = room / total;
    (left * shrink, right * shrink)
}

/// Keep the open sidebars from squeezing the workspace out (a smaller window, a layout saved on a
/// larger screen).
pub fn fit(area: &mut DockArea, window: &mut Window, cx: &mut Context<DockArea>) {
    let width = |region| match area.is_dock_open(region) {
        true => area.dock_size(region).map_or(0.0, f32::from),
        false => 0.0,
    };
    let (left, right) = (width(DockPlacement::Left), width(DockPlacement::Right));
    let (l, r) = fitted(f32::from(window.viewport_size().width), left, right);
    for (region, was, now) in [
        (DockPlacement::Left, left, l),
        (DockPlacement::Right, right, r),
    ] {
        if now < was {
            area.set_dock_size(region, px(now), window, cx);
        }
    }
}

impl crate::shell::Shell {
    /// The bottom panel opens on the Queue at the first job, or on the Log at the first error, when it
    /// has not been open yet.
    pub(crate) fn open_bottom_on_activity(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(seen) = self.bottom_waiting else {
            return;
        };
        let bridge = self.bridge.read(cx);
        let jobs = bridge.board().jobs().next().is_some();
        let len = bridge.log_len();
        let error = (seen..len).any(|i| {
            bridge
                .log_line(i)
                .is_some_and(|l| l.severity == crate::bridge::Severity::Error)
        });
        self.bottom_waiting = Some(len);
        let panel = if jobs {
            PanelKind::Queue
        } else if error {
            PanelKind::Log
        } else {
            return;
        };
        self.bottom_waiting = None;
        if !self.region_open(DockPlacement::Bottom, cx) {
            self.show_panel(panel, window, cx);
        }
    }

    /// Outputs opens by itself once: at the first output, when it has not been shown yet. A right sidebar
    /// that shows Models stays as it is.
    pub(crate) fn open_outputs_on_first(
        &mut self,
        event: &graft_core::EngineEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        use graft_engine::{OutputKind, RunEvent};
        let graft_core::EngineEvent::Run { run } = event else {
            return;
        };
        let (RunEvent::NodeOutputs { outputs, .. } | RunEvent::JobFinished { outputs, .. }) = run
        else {
            return;
        };
        if self.outputs_waiting
            && !self.region_open(DockPlacement::Right, cx)
            && outputs.iter().any(|o| o.kind == OutputKind::Saved)
        {
            self.outputs_waiting = false;
            self.show_panel(PanelKind::Outputs, window, cx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fitted;
    use graft_tokens::dock::WORKSPACE_MIN;

    #[test]
    fn sidebars_shrink_together_until_the_workspace_fits() {
        assert_eq!(fitted(1600.0, 300.0, 320.0), (300.0, 320.0));
        let (l, r) = fitted(900.0, 400.0, 400.0);
        assert_eq!(l, r);
        assert!((900.0 - l - r - WORKSPACE_MIN).abs() < 0.01);
        assert_eq!(fitted(900.0, 0.0, 0.0), (0.0, 0.0));
    }
}

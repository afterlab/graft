//! The default dock arrangement: the graph fills the window and one bottom dock holds the Queue,
//! Outputs and Log tabs (collapsible, resizable, remembered). A left or right dock exists only when a lane enabled a sidebar entry on that side
//! (`crate::sidebar`). The bottom dock starts
//! collapsed to its tab strip and opens at the first job or log error.
//!
//! Models is not a dock panel: it is the Models dialog (Window menu) and the loader pickers.

use gpui_kit::component::dock::{DockArea, DockLayout, DockPlacement};
use gpui_kit::*;
use graft_tokens::{self as tk, breakpoints::Breakpoint};

use crate::panels::{PanelKind, PanelSet};
use crate::sidebar::{self, Side};

fn tabs(panels: &PanelSet, kinds: &[PanelKind], cx: &App) -> DockLayout {
    kinds.iter().fold(DockLayout::tabs(), |layout, kind| {
        layout.panel_view(panels.handle(*kind), cx)
    })
}

/// Replace everything in `area` with the default arrangement (the same at every breakpoint).
pub fn install_default(
    area: &mut DockArea,
    _bp: Breakpoint,
    panels: &PanelSet,
    window: &mut Window,
    cx: &mut Context<DockArea>,
) {
    area.set_center(tabs(panels, &[PanelKind::Graph], cx), window, cx);
    area.set_dock(
        DockPlacement::Bottom,
        tabs(
            panels,
            &[PanelKind::Queue, PanelKind::Outputs, PanelKind::Log],
            cx,
        ),
        window,
        cx,
    );
    // The dock takes a share of the window, so a short window keeps most of its height for the graph.
    let share = f32::from(window.viewport_size().height) * tk::dock::BOTTOM_SHARE;
    area.set_dock_size(
        DockPlacement::Bottom,
        px(share.clamp(tk::dock::BOTTOM_MIN_HEIGHT, tk::dock::BOTTOM_HEIGHT)),
        window,
        cx,
    );
    area.set_dock_collapsible(DockPlacement::Bottom, true, window, cx);
    for side in [Side::Left, Side::Right] {
        let placement = side.placement();
        let views: Vec<_> = sidebar::on(side)
            .filter_map(|e| panels.sidebar(e.name))
            .collect();
        if views.is_empty() {
            area.remove_dock(placement, window, cx);
            continue;
        }
        let layout = views
            .into_iter()
            .fold(DockLayout::tabs(), |l, v| l.panel_view(v, cx));
        area.set_dock(placement, layout, window, cx);
        area.set_dock_size(placement, px(tk::dock::SIDEBAR_WIDTH), window, cx);
        area.set_dock_collapsible(placement, true, window, cx);
    }
    // Nothing to show yet: only the tab strip until there is a job or a log error.
    if area.is_dock_open(DockPlacement::Bottom) {
        area.toggle_dock(DockPlacement::Bottom, window, cx);
    }
}

impl crate::shell::Shell {
    /// The collapsed first-start dock opens on the Queue at the first job, or on the Log at the first error.
    pub(crate) fn open_dock_on_activity(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(seen) = self.dock_waiting else {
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
        self.dock_waiting = Some(len);
        let panel = if jobs {
            PanelKind::Queue
        } else if error {
            PanelKind::Log
        } else {
            return;
        };
        self.dock_waiting = None;
        if !self.bottom_dock_open(cx) {
            self.show_panel_pub(panel, window, cx);
        }
    }
}

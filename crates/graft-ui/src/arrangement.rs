//! The default dock arrangement: the graph fills the window and one bottom dock holds the Queue,
//! Outputs and Log tabs (collapsible, resizable, remembered). There are no side docks.
//!
//! Models is not a dock panel: it is the Models dialog (Window menu) and the loader pickers.

use gpui_kit::component::dock::{DockArea, DockLayout, DockPlacement};
use gpui_kit::*;
use graft_tokens::{self as tk, breakpoints::Breakpoint};

use crate::panels::{PanelKind, PanelSet};

fn tabs(panels: &PanelSet, kinds: &[PanelKind], cx: &App) -> DockLayout {
    kinds.iter().fold(DockLayout::tabs(), |layout, kind| layout.panel_view(panels.handle(*kind), cx))
}

/// Replace everything in `area` with the default arrangement (the same at every breakpoint).
pub fn install_default(area: &mut DockArea, _bp: Breakpoint, panels: &PanelSet, window: &mut Window, cx: &mut Context<DockArea>) {
    area.set_center(tabs(panels, &[PanelKind::Graph], cx), window, cx);
    area.set_dock(DockPlacement::Bottom, tabs(panels, &[PanelKind::Queue, PanelKind::Outputs, PanelKind::Log], cx), window, cx);
    // The dock takes a share of the window, so a short window keeps most of its height for the graph.
    let share = f32::from(window.viewport_size().height) * tk::dock::BOTTOM_SHARE;
    area.set_dock_size(DockPlacement::Bottom, px(share.clamp(tk::dock::BOTTOM_MIN_HEIGHT, tk::dock::BOTTOM_HEIGHT)), window, cx);
    area.set_dock_collapsible(DockPlacement::Bottom, true, window, cx);
    area.remove_dock(DockPlacement::Left, window, cx);
    area.remove_dock(DockPlacement::Right, window, cx);
}

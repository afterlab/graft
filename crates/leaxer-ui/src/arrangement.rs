//! The default dock arrangements per breakpoint, built from the shared panel entities.
//!
//! | Breakpoint | Centre | Right | Bottom |
//! |---|---|---|---|
//! | Wide, Medium | Graph | Inspector | Queue, Outputs, Log tabs |
//! | Narrow | Graph | (sheet) | Queue, Outputs, Log tabs |
//!
//! Models is no longer a dock panel: it is the Models dialog (Window menu) and the loader pickers.

use gpui_kit::component::dock::{DockArea, DockLayout, DockPlacement};
use gpui_kit::*;
use leaxer_tokens::{self as tk, breakpoints::Breakpoint};

use crate::panels::{PanelKind, PanelSet};

fn tabs(panels: &PanelSet, kinds: &[PanelKind], cx: &App) -> DockLayout {
    kinds.iter().fold(DockLayout::tabs(), |layout, kind| layout.panel_view(panels.handle(*kind), cx))
}

/// Replace everything in `area` with the default arrangement for `bp`.
pub fn install_default(area: &mut DockArea, bp: Breakpoint, panels: &PanelSet, window: &mut Window, cx: &mut Context<DockArea>) {
    area.set_center(tabs(panels, &[PanelKind::Graph], cx), window, cx);
    area.set_dock(DockPlacement::Bottom, tabs(panels, &[PanelKind::Queue, PanelKind::Outputs, PanelKind::Log], cx), window, cx);
    area.set_dock_size(DockPlacement::Bottom, px(tk::dock::BOTTOM_HEIGHT), window, cx);
    area.set_dock_collapsible(DockPlacement::Bottom, true, window, cx);
    if bp == Breakpoint::Narrow {
        area.remove_dock(DockPlacement::Right, window, cx);
        return;
    }
    area.remove_dock(DockPlacement::Left, window, cx);
    area.set_dock(DockPlacement::Right, tabs(panels, &[PanelKind::Inspector], cx), window, cx);
    area.set_dock_size(DockPlacement::Right, px(tk::dock::RIGHT_WIDTH), window, cx);
    area.set_dock_collapsible(DockPlacement::Right, true, window, cx);
}

//! The default dock arrangements per breakpoint, built from the shared panel entities.
//!
//! | Breakpoint | Left | Centre | Right | Bottom |
//! |---|---|---|---|---|
//! | Wide | Models | Graph | Inspector over Outputs | Queue, Log tabs |
//! | Medium | Models | Graph | Inspector, Outputs tabs | Queue, Log tabs |
//! | Narrow | (sheet) | Graph | (sheet) | Queue, Log tabs |

use gpui_kit::component::dock::{DockArea, DockLayout, DockPlacement};
use gpui_kit::*;
use leaxer_tokens::{self as tk, breakpoints::Breakpoint};

use crate::panels::{PanelKind, PanelSet};

fn tabs(panels: &PanelSet, kinds: &[PanelKind], cx: &App) -> DockLayout {
    kinds.iter().fold(DockLayout::tabs(), |layout, kind| layout.panel_view(panels.handle(*kind), cx))
}

fn right_layout(bp: Breakpoint, panels: &PanelSet, cx: &App) -> DockLayout {
    match bp {
        Breakpoint::Wide => DockLayout::v_split()
            .child(tabs(panels, &[PanelKind::Inspector], cx), None)
            .child(tabs(panels, &[PanelKind::Outputs], cx), None),
        _ => tabs(panels, &[PanelKind::Inspector, PanelKind::Outputs], cx),
    }
}

/// Replace everything in `area` with the default arrangement for `bp`.
pub fn install_default(area: &mut DockArea, bp: Breakpoint, panels: &PanelSet, window: &mut Window, cx: &mut Context<DockArea>) {
    area.set_center(tabs(panels, &[PanelKind::Graph], cx), window, cx);
    area.set_dock(DockPlacement::Bottom, tabs(panels, &[PanelKind::Queue, PanelKind::Log], cx), window, cx);
    area.set_dock_size(DockPlacement::Bottom, px(tk::dock::BOTTOM_HEIGHT), window, cx);
    area.set_dock_collapsible(DockPlacement::Bottom, true, window, cx);
    if bp == Breakpoint::Narrow {
        area.remove_dock(DockPlacement::Left, window, cx);
        area.remove_dock(DockPlacement::Right, window, cx);
        return;
    }
    area.set_dock(DockPlacement::Left, tabs(panels, &[PanelKind::Models], cx), window, cx);
    area.set_dock_size(DockPlacement::Left, px(tk::dock::LEFT_WIDTH), window, cx);
    area.set_dock_collapsible(DockPlacement::Left, true, window, cx);
    area.set_dock(DockPlacement::Right, right_layout(bp, panels, cx), window, cx);
    area.set_dock_size(DockPlacement::Right, px(tk::dock::RIGHT_WIDTH), window, cx);
    area.set_dock_collapsible(DockPlacement::Right, true, window, cx);
}

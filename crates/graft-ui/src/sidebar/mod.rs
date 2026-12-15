//! The sidebar host (C0-ui, SM21): panels that live in the left or right dock beside the canvas. A lane
//! module owns a `static SidebarEntry` and is listed once in [`ENTRIES`]; an entry shows when its
//! `enabled` is true. The shell registers the enabled entries with the dock, puts them in the left or right dock
//! of the default arrangement and toggles the docks (View > Left Sidebar, Right Sidebar). A dock with no enabled entry
//! does not exist.

mod gallery;
mod library;

use gpui_kit::component::dock::{
    BasePanel, BasePanelView, DockPlacement, Panel, PanelControl, PanelEvent, panel_handle,
};
use gpui_kit::*;
use graft_tokens as tk;
use std::sync::Arc;

use crate::bridge::EngineBridge;
use crate::theme::{self, StyledExt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub fn placement(self) -> DockPlacement {
        match self {
            Side::Left => DockPlacement::Left,
            Side::Right => DockPlacement::Right,
        }
    }
}

/// Builds the panel view of an entry (called once per window).
pub type Build = fn(&Entity<EngineBridge>, &mut App) -> Arc<dyn BasePanelView>;

pub struct SidebarEntry {
    /// The persisted panel name (`graft.sidebar.<name>`); never change one once shipped.
    pub name: &'static str,
    pub title: &'static str,
    pub side: Side,
    pub enabled: bool,
    pub build: Build,
}

impl SidebarEntry {
    /// A registered entry that is not shown yet; `build` draws a placeholder.
    pub const fn stub(name: &'static str, title: &'static str, side: Side) -> Self {
        Self {
            name,
            title,
            side,
            enabled: false,
            build: placeholder_build,
        }
    }
}

fn placeholder_build(_: &Entity<EngineBridge>, cx: &mut App) -> Arc<dyn BasePanelView> {
    // Only reached when a lane enables an entry without a build; shows its name.
    Placeholder::view("graft.sidebar.placeholder", "Sidebar", cx)
}

/// Every sidebar a lane module adds, in tab order.
pub static ENTRIES: &[&SidebarEntry] = &[
    &gallery::ENTRY,
    &library::ENTRY,
    &crate::models::info::SIDEBAR,
    &crate::models::manage::SIDEBAR,
    &crate::canvas::frames_panel::SIDEBAR,
];

/// The enabled entries of one side.
pub fn on(side: Side) -> impl Iterator<Item = &'static SidebarEntry> {
    ENTRIES
        .iter()
        .copied()
        .filter(move |e| e.enabled && e.side == side)
}

pub fn enabled() -> impl Iterator<Item = &'static SidebarEntry> {
    ENTRIES.iter().copied().filter(|e| e.enabled)
}

/// Whether a saved layout may name this panel.
pub fn is_registered(name: &str) -> bool {
    enabled().any(|e| e.name == name)
}

/// A plain panel with a title: what a lane starts from.
pub struct Placeholder {
    name: &'static str,
    title: &'static str,
    focus: FocusHandle,
}

impl Placeholder {
    pub fn view(name: &'static str, title: &'static str, cx: &mut App) -> Arc<dyn BasePanelView> {
        panel_handle(cx.new(|cx| Placeholder {
            name,
            title,
            focus: cx.focus_handle(),
        }))
    }
}

impl EventEmitter<PanelEvent> for Placeholder {}

impl Focusable for Placeholder {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for Placeholder {
    fn panel_name(&self) -> &'static str {
        self.name
    }

    fn closable(&self, _: &App) -> bool {
        false
    }
}

impl Panel for Placeholder {
    fn tab_name(&self, _: &App) -> Option<SharedString> {
        Some(self.title.into())
    }

    fn title(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        self.title
    }

    fn zoom_control(&self, _: &App) -> Option<PanelControl> {
        None
    }
}

impl Render for Placeholder {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div()
            .size_full()
            .p(theme::px_space(tk::Space::M))
            .type_role(tk::TypeRole::Ui)
            .text_color(theme::color(tk::ColorRole::Faint))
            .child(self.title)
    }
}

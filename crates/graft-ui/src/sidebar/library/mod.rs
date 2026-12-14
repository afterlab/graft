//! The Library sidebar (lane UIB, package LS): the starter templates (every `assets/templates/*.graft`, embedded
//! at build time, so a family package ships its template by adding a file) and the workflows on disk (recent
//! files and the examples folder), with a search and a tag filter. A click selects, a double click or Open
//! starts a new workflow from a template, or opens the file.

mod panel;
mod render;
mod scan;

use gpui_kit::component::dock::{BasePanelView, panel_handle};
use gpui_kit::*;
use std::sync::Arc;

use super::{Side, SidebarEntry};
use crate::bridge::EngineBridge;

pub static ENTRY: SidebarEntry = SidebarEntry {
    name: panel::NAME,
    title: "Library",
    side: Side::Left,
    enabled: true,
    build,
};

fn build(bridge: &Entity<EngineBridge>, cx: &mut App) -> Arc<dyn BasePanelView> {
    let bridge = bridge.clone();
    panel_handle(cx.new(|cx| panel::LibraryPanel::new(bridge, cx)))
}

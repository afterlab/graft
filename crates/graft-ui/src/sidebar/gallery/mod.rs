//! The Gallery sidebar (lane UIB, package GS): the recent outputs of the outputs folder and of this
//! session's runs as thumbnails, newest first, with a kind filter and a name search. A click selects,
//! a double click opens with the system app; the selected output can be shown in its folder or deleted
//! (with its manifest sidecar). Dragging a thumbnail onto the canvas drops the file there, the same as a
//! drop from the file manager. Images with transparency are drawn over a checkerboard.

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
    title: "Gallery",
    side: Side::Left,
    enabled: true,
    build,
};

fn build(bridge: &Entity<EngineBridge>, cx: &mut App) -> Arc<dyn BasePanelView> {
    let bridge = bridge.clone();
    panel_handle(cx.new(|cx| panel::GalleryPanel::new(bridge, cx)))
}

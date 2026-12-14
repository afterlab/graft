//! MM: manage the model files (sidebar "Model Files"): disk use per model folder, files with the same
//! SHA-256 and move-to-trash with a confirmation, and extra model folders imported from ComfyUI's
//! `extra_model_paths.yaml`, a ComfyUI folder or an Automatic1111 / Forge install. The registry
//! never writes into a model folder; only a delete you confirm (to the OS trash) touches files.

mod import;
mod panel;
mod scan;
mod trash;

use gpui_kit::component::dock::{BasePanelView, panel_handle};
use gpui_kit::*;
use std::sync::Arc;

use crate::bridge::EngineBridge;
use crate::mounts::Section;
use crate::sidebar::{Side, SidebarEntry};

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

fn build(bridge: &Entity<EngineBridge>, cx: &mut App) -> Arc<dyn BasePanelView> {
    let bridge = bridge.clone();
    panel_handle(cx.new(|cx| panel::ManagePanel::new(bridge, cx)))
}

/// The Model Files sidebar on the sidebar host (right dock, beside Model Info).
pub static SIDEBAR: SidebarEntry = SidebarEntry {
    name: "graft.sidebar.model_files",
    title: "Model Files",
    side: Side::Right,
    enabled: true,
    build,
};

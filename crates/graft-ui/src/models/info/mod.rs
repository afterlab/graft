//! The Model Info sidebar (MI, right dock): pick a model from its own searchable list, or pick one
//! in a loader (the sidebar follows the picker), and see its preview, trigger words, base model and
//! description from its sidecars and header; edit notes, trigger words and the per-model defaults
//! (sampler, scheduler, steps, CFG, shift) saved to `<stem>.json` beside the model; look it up on
//! Civitai by its SHA-256 on request. Reading and writing is `graft_registry::sidecar`.

mod panel;
mod render;

use gpui_kit::component::dock::{BasePanelView, panel_handle};
use gpui_kit::*;
use std::sync::Arc;

use crate::bridge::EngineBridge;
use crate::mounts::Section;
use crate::sidebar::{Side, SidebarEntry};

pub(crate) use panel::ModelInfoPanel;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

fn build(bridge: &Entity<EngineBridge>, cx: &mut App) -> Arc<dyn BasePanelView> {
    let bridge = bridge.clone();
    panel_handle(cx.new(|cx| ModelInfoPanel::new(bridge, cx)))
}

/// The model info sidebar on the sidebar host (right dock).
pub static SIDEBAR: SidebarEntry = SidebarEntry {
    name: "graft.sidebar.model_info",
    title: "Model Info",
    side: Side::Right,
    enabled: true,
    build,
};

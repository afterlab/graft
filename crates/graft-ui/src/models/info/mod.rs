//! Mount stub from C0-ui (SM21). Lane UIM fills this module; no other lane edits it.
//! MI: the model info sidebar (preview, trigger words, notes, defaults).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// The model info sidebar on the sidebar host (right dock); set `enabled` and `build` to show it.
pub static SIDEBAR: crate::sidebar::SidebarEntry = crate::sidebar::SidebarEntry::stub("graft.sidebar.model_info", "Model Info", crate::sidebar::Side::Right);

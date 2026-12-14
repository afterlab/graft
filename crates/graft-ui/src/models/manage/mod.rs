//! Mount stub from C0-ui (SM21). Lane UIC fills this module; no other lane edits it.
//! MM: manage model files (move, delete, rescan).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

//! Mount stub from C0-ui (SM21). Lane UIM fills this module; no other lane edits it.
//! MI/Z2: the loader picker additions (per-model defaults applied when a model is picked).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

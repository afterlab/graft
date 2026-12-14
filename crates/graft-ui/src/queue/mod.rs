//! Mount stub from C0-ui (SM21). Lane UIQ fills this module; no other lane edits it.
//! QW/QU: the queue view (reorder, pause, priorities); the existing run list stays in `runs`.
//!
//! Mounts: `install` runs once at start-up (register actions and key handlers there) and
//! `menu_items` adds rows to the menu named by the section (`crate::mounts`).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

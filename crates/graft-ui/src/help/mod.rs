//! Mount stub from C0-ui (SM21). Lane UIB fills this module; no other lane edits it.
//! TR: the first-run tour and Help content; `overlay` draws over the canvas.
//!
//! Mounts: `install` runs once at start-up (register actions and key handlers there) and
//! `menu_items` adds rows to the menu named by the section (`crate::mounts`).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// A dismissable overlay over the canvas (the first-run tour). The shell draws it above the canvas; `None` draws nothing.
pub(crate) fn overlay(_window: &mut Window, _cx: &mut App) -> Option<AnyElement> {
    None
}

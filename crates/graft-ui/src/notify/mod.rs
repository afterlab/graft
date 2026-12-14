//! Mount stub from C0-ui (SM21). Lane UIQ fills this module; no other lane edits it.
//! DP/QU: desktop notifications when a run finishes or fails, and their Preferences page.
//!
//! Mounts: `install` runs once at start-up (register actions and key handlers there) and
//! `menu_items` adds rows to the menu named by the section (`crate::mounts`).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// The Preferences page (`crate::prefs` page registry); set `enabled` and `render` to show it.
pub static PREFS_PAGE: crate::prefs::ExtraPage = crate::prefs::ExtraPage::hidden("Notify");

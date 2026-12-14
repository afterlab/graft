//! The undo-history list (lane UIQ): View > Undo History (Ctrl+H) shows the canvas's edits, newest last, and
//! clicking a row steps back or forward to it. The list itself is drawn by the canvas (`canvas::panes`),
//! which owns the document's history; this module adds the menu row.
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use gpui_kit::*;

use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(section: Section) -> Vec<MenuItem> {
    match section {
        Section::View => vec![MenuItem::action(
            "Undo History",
            crate::actions::ToggleHistory,
        )],
        _ => Vec::new(),
    }
}

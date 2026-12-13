//! Preferences > Keyboard Shortcuts: a read-only list made from the keymap the app binds
//! (`actions::SHORTCUTS`), grouped by where each shortcut works.

use gpui_kit::*;
use graft_tokens as tk;

use super::ui::{group, heading, note};
use crate::actions::{ctx, keys_text, SHORTCUTS};
use crate::theme::{self, StyledExt};

fn place(context: Option<&str>) -> &'static str {
    match context {
        None | Some(ctx::SHELL) => "Anywhere in the window",
        Some(ctx::CANVAS) => "On the canvas",
        Some(ctx::CANVAS_KEYS) => "On the canvas, while no text field has the keyboard",
        Some(_) => "In a panel",
    }
}

pub(super) fn keys_page() -> Div {
    let mut page = div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::L))
        .child(heading("Keyboard Shortcuts", "Every shortcut Graft binds, from its keymap. Menus show the same keys beside their items."));
    let places: Vec<&'static str> = {
        let mut v: Vec<&'static str> = SHORTCUTS.iter().map(|s| place(s.context)).collect();
        v.dedup();
        let mut seen = Vec::new();
        v.retain(|p| if seen.contains(p) { false } else { seen.push(*p); true });
        v
    };
    for p in places {
        // One row per action label: the keys bound to it, joined.
        let mut rows: Vec<(&'static str, Vec<String>)> = Vec::new();
        for s in SHORTCUTS.iter().filter(|s| place(s.context) == p) {
            match rows.iter_mut().find(|(label, _)| *label == s.label) {
                Some((_, keys)) => keys.push(keys_text(s.keys)),
                None => rows.push((s.label, vec![keys_text(s.keys)])),
            }
        }
        let mut g = group(p);
        for (label, keys) in rows {
            g = g.child(
                div()
                    .flex()
                    .items_center()
                    .gap(theme::px_space(tk::Space::S))
                    .child(div().flex_1().min_w_0().type_role(tk::TypeRole::Ui).child(label))
                    .child(div().flex_none().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(keys.join("  or  "))),
            );
        }
        page = page.child(g);
    }
    page.child(note("Escape closes Preferences, dialogs and menus.", tk::ColorRole::Faint))
}

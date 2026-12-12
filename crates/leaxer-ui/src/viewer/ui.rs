//! Small widgets the viewer shares: text buttons, chips, size formatting.

use gpui_kit::*;
use leaxer_tokens as tk;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// A text button: hover = one ladder step up, pressed = one down, active = selection wash.
pub fn text_button(id: impl Into<ElementId>, label: impl Into<SharedString>, active: bool, enabled: bool) -> Stateful<Div> {
    let ink = match (enabled, active) {
        (false, _) => tk::ColorRole::Faint,
        (true, true) => tk::ColorRole::Foreground,
        (true, false) => tk::ColorRole::Muted,
    };
    let resting = if active { theme::hsla(tk::selection_wash()) } else { gpui_kit::transparent_black() };
    let button = div()
        .id(id)
        .h(theme::px_size(tk::Size::Control))
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xs))
        .px(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(resting)
        .text_color(theme::color(ink))
        .type_role(tk::TypeRole::Ui)
        .whitespace_nowrap()
        .child(label.into());
    if enabled {
        button
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))).text_color(theme::color(tk::ColorRole::Foreground)))
            .active(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
    } else {
        button
    }
}

/// A text button with a leading icon.
pub fn icon_text_button(id: impl Into<ElementId>, glyph: Icon, label: impl Into<SharedString>, enabled: bool) -> Stateful<Div> {
    let ink = if enabled { tk::ColorRole::Muted } else { tk::ColorRole::Faint };
    text_button(id, label, false, enabled).child(icon(glyph, tk::Size::IconSmall, ink)).flex_row_reverse()
}

/// A small filled tag ("A", "B").
pub fn tag(label: impl Into<SharedString>, fill: tk::ColorRole) -> Div {
    div()
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(fill))
        .text_color(theme::color(tk::ColorRole::OnAccent))
        .type_role(tk::TypeRole::UiSmallStrong)
        .child(label.into())
}

/// A centred icon and one line of text: empty and error states of a pane.
pub fn message(glyph: Icon, text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
    div()
        .size_full()
        .flex()
        .flex_col()
        .items_center()
        .justify_center()
        .gap(theme::px_space(tk::Space::S))
        .p(theme::px_space(tk::Space::L))
        .text_color(theme::color(role))
        .type_role(tk::TypeRole::Ui)
        .child(icon(glyph, tk::Size::IconLarge, role))
        .child(div().text_center().child(text.into()))
}

pub fn human_bytes(bytes: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KB", "MB", "GB"];
    let mut value = bytes as f64;
    let mut unit = 0;
    while value >= 1024.0 && unit < UNITS.len() - 1 {
        value /= 1024.0;
        unit += 1;
    }
    if unit == 0 { format!("{bytes} B") } else { format!("{value:.1} {}", UNITS[unit]) }
}

//! Window chrome around the dock: the shared bar recipe, icon buttons and the status text. Pure view
//! code over the tokens.

use gpui_kit::*;
use graft_tokens as tk;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// A square icon button: hover = one ladder step up, pressed = one down, active = selection wash.
pub fn icon_button(
    id: impl Into<ElementId>,
    glyph: Icon,
    active: bool,
    enabled: bool,
) -> Stateful<Div> {
    let side = theme::px_size(tk::Size::Control);
    let ink = match (enabled, active) {
        (false, _) => tk::ColorRole::Faint,
        (true, true) => tk::ColorRole::Foreground,
        (true, false) => tk::ColorRole::Muted,
    };
    let resting = if active {
        theme::hsla(tk::selection_wash())
    } else {
        gpui_kit::transparent_black()
    };
    let button = div()
        .id(id)
        .role(Role::Button)
        .aria_label(crate::icons::spoken(glyph))
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(resting)
        .child(icon(glyph, tk::Size::Icon, ink));
    if enabled {
        button
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
            .active(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
    } else {
        button
    }
}

/// The shared bar recipe: surface fill, hairline on the inner edge.
pub fn bar(edge_below: bool) -> Div {
    let line = theme::color(tk::ColorRole::Border);
    let base = div()
        .w_full()
        .flex_none()
        .flex()
        .items_center()
        .px(theme::px_space(tk::Space::S))
        .gap(theme::px_space(tk::Space::S))
        .bg(theme::color(tk::ColorRole::Surface));
    if edge_below {
        base.border_b_1().border_color(line)
    } else {
        base.border_t_1().border_color(line)
    }
}

pub fn title_bar_height() -> Pixels {
    theme::px_size(tk::Size::TitleBar)
}

pub fn status_bar_height() -> Pixels {
    theme::px_size(tk::Size::Control)
}

/// Words in the status bar (the Ui face; numbers use [`status_value`]).
pub fn status_text(text: impl Into<SharedString>) -> Div {
    div()
        .flex_none()
        .whitespace_nowrap()
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text.into())
}

/// A number in the status bar (the mono face: readings, durations).
pub fn status_value(text: impl Into<SharedString>) -> Div {
    status_text(text).type_role(tk::TypeRole::Value)
}

/// Status text that gives way to the labels on its right: it ends in an ellipsis instead of pushing them off the bar.
pub fn status_text_shrink(text: impl Into<SharedString>) -> Div {
    div()
        .min_w_0()
        .overflow_hidden()
        .text_ellipsis()
        .whitespace_nowrap()
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text.into())
}

/// A clickable status bar item: padded, with a hover state like the icon buttons.
pub fn status_item(id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .h_full()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xs))
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
}

/// The thin line between groups of the status bar.
pub fn status_divider() -> Div {
    div()
        .w(theme::px_size(tk::Size::Hairline))
        .h(theme::px_size(tk::Size::IconSmall))
        .flex_none()
        .bg(theme::color(tk::ColorRole::Border))
}

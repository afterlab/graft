//! Window chrome around the regions: the shared bar recipe, icon buttons and the status text. Pure view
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
    let ink = match (enabled, active) {
        (false, _) => tk::ColorRole::Faint,
        (true, true) => tk::ColorRole::Foreground,
        (true, false) => tk::ColorRole::Muted,
    };
    square(id, active, enabled)
        .aria_label(crate::icons::spoken(glyph))
        .child(icon(glyph, tk::Size::Icon, ink))
}

/// The place of an icon button while what it was asked for is on its way.
pub fn busy_button(id: impl Into<ElementId>) -> Stateful<Div> {
    let side = theme::px_size(tk::Size::Icon);
    square(id, false, true).child(crate::spinner::spinner(
        side,
        theme::color(tk::ColorRole::Muted),
    ))
}

fn square(id: impl Into<ElementId>, active: bool, enabled: bool) -> Stateful<Div> {
    let side = theme::px_size(tk::Size::Control);
    let resting = if active {
        theme::hsla(tk::selection_wash())
    } else {
        gpui_kit::transparent_black()
    };
    let button = div()
        .id(id)
        .role(Role::Button)
        .size(side)
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(resting);
    if enabled {
        button
            .cursor_pointer()
            .hover(|s| s.bg(theme::hsla(tk::surface(3, tk::State::Normal))))
            .active(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
    } else {
        crate::widgets::disabled(button)
    }
}

/// The menu row and the status bar: the chrome surface, with the divider on the inner edge.
pub fn bar(edge_below: bool) -> Div {
    let line = theme::color(tk::ColorRole::Divider);
    let base = div()
        .w_full()
        .flex_none()
        .flex()
        .items_center()
        .px(theme::px_space(tk::Space::S))
        .gap(theme::px_space(tk::Space::S))
        .bg(theme::color(tk::ColorRole::Chrome));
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
    theme::px_size(tk::Size::StatusBar)
}

/// A panel's button in the status bar: a bright icon on a neutral fill while the panel shows, a muted
/// icon otherwise.
pub fn panel_button(id: impl Into<ElementId>, glyph: Icon, shown: bool) -> Stateful<Div> {
    let height = theme::px_size(tk::Size::StatusButton);
    let (fill, ink) = if shown {
        (
            theme::color(tk::ColorRole::ChromeLit),
            tk::ColorRole::Foreground,
        )
    } else {
        (gpui_kit::transparent_black(), tk::ColorRole::Muted)
    };
    div()
        .id(id)
        .role(Role::Button)
        .h(height)
        .w(height + theme::px_space(tk::Space::S))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(fill)
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::ChromeLit)))
        .child(icon(glyph, tk::Size::Icon, ink))
}

/// A short message in the status bar: an icon and words, bright when it needs the user.
pub fn status_note(glyph: Icon, text: impl Into<SharedString>, loud: bool) -> Div {
    let ink = if loud {
        tk::ColorRole::Foreground
    } else {
        tk::ColorRole::Muted
    };
    div()
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xs))
        .child(icon(glyph, tk::Size::IconSmall, ink))
        .child(status_text(text).text_color(theme::color(ink)))
}

/// A reading in the status bar: mono digits in a box `chars` wide, so nothing moves as the value changes.
pub fn status_reading(text: String, chars: usize, ink: tk::ColorRole) -> Div {
    let advance = tk::font(tk::TypeRole::Value).size * tk::canvas::MONO_ADVANCE;
    status_value(text)
        .w(theme::scaled(advance * chars as f32).ceil())
        .flex()
        .justify_end()
        .text_color(theme::color(ink))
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

/// A clickable status bar item: padded, with a hover state like the panel buttons.
pub fn status_item(id: impl Into<ElementId>) -> Stateful<Div> {
    div()
        .id(id)
        .h(theme::px_size(tk::Size::StatusButton))
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::Xs))
        .px(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Small))
        .cursor_pointer()
        .hover(|s| s.bg(theme::color(tk::ColorRole::ChromeLit)))
}

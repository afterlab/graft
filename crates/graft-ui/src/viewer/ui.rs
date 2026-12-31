//! Small widgets the viewer shares: text buttons, chips, size formatting.

use gpui_kit::*;
use graft_tokens as tk;
use std::{cell::Cell, rc::Rc};

use crate::icons::{Icon, icon};
use crate::popup::{self, Item};
use crate::theme::{self, StyledExt};

/// A text button: hover = one ladder step up, pressed = one down, active = selection wash.
pub fn text_button(id: impl Into<ElementId>, label: impl Into<SharedString>, active: bool, enabled: bool) -> Stateful<Div> {
    let ink = match (enabled, active) {
        (false, _) => tk::ColorRole::Faint,
        (true, true) => tk::ColorRole::Foreground,
        (true, false) => tk::ColorRole::Muted,
    };
    let resting = if active { theme::hsla(tk::selection_wash()) } else { gpui_kit::transparent_black() };
    let label: SharedString = label.into();
    let id = id.into();
    let selector = id.clone();
    let button = div()
        .id(id)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(label.clone())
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
        .child(label);
    if enabled {
        // Tab reaches it; Enter and Space press it.
        button
            .tab_index(0)
            .border_1()
            .border_color(gpui_kit::transparent_black())
            .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)))
            .cursor_pointer()
            .hover(move |s| {
                // The chosen one of a group keeps its fill under the pointer.
                let fill = if active { resting } else { theme::hsla(tk::surface(2, tk::State::Normal)) };
                s.bg(fill).text_color(theme::color(tk::ColorRole::Foreground))
            })
            .active(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
    } else {
        crate::widgets::disabled(button.border_1().border_color(gpui_kit::transparent_black()))
    }
}

/// A text button with a leading icon.
pub fn icon_text_button(id: impl Into<ElementId>, glyph: Icon, label: impl Into<SharedString>, enabled: bool) -> Stateful<Div> {
    let ink = if enabled { tk::ColorRole::Muted } else { tk::ColorRole::Faint };
    text_button(id, label, false, enabled).child(icon(glyph, tk::Size::IconSmall, ink)).flex_row_reverse()
}

/// A text button that opens the menu `items` gives, under its left edge; `lit` while something in the menu is on.
pub fn menu_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    lit: bool,
    items: impl Fn() -> Vec<Item> + 'static,
) -> Stateful<Div> {
    let ink = if lit { tk::ColorRole::Foreground } else { tk::ColorRole::Muted };
    let corner = Rc::new(Cell::new(Point::default()));
    let seen = corner.clone();
    text_button(id, label, false, true)
        .relative()
        .text_color(theme::color(ink))
        .child(icon(Icon::CaretDown, tk::Size::IconSmall, tk::ColorRole::Muted))
        .child(canvas(move |b, _, _| seen.set(b.bottom_left()), |_, _, _, _| {}).absolute().inset_0())
        .on_click(move |_, window, cx| popup::open(items(), corner.get(), window, cx))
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


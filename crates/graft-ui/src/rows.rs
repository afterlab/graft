//! What the panels are made of: dense one-line rows with one height, indent and icon column, a section
//! heading, the search field and the panel's body. Every list in a sidebar or the bottom panel uses
//! these, so the panels read as one system.

use gpui_kit::component::Sizable;
use gpui_kit::component::input::{Input, InputState};
use gpui_kit::*;
use graft_tokens as tk;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// The space between a panel's edge and what is in it: headers, rows, fields and text share it.
pub fn inset() -> Pixels {
    theme::px_space(tk::Space::M)
}

/// The height of a row.
pub fn height() -> Pixels {
    theme::px_size(tk::Size::PanelRow)
}

/// A panel's body: the panel surface and text, filling the space under the region's header.
pub fn body(focus: &FocusHandle) -> Div {
    div()
        .track_focus(focus)
        .size_full()
        .flex()
        .flex_col()
        .bg(theme::color(tk::ColorRole::Surface))
        .type_role(tk::TypeRole::Ui)
        .text_color(theme::color(tk::ColorRole::Foreground))
}

/// A list row: full width, one line; the selected one has one highlight from edge to edge.
pub fn row(id: impl Into<ElementId>, selected: bool) -> Stateful<Div> {
    let fill = if selected {
        theme::hsla(tk::selection_wash())
    } else {
        gpui_kit::transparent_black()
    };
    let row = div()
        .id(id)
        .role(Role::ListItem)
        .w_full()
        .h(height())
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .px(inset())
        .bg(fill)
        .cursor_pointer();
    if selected {
        row
    } else {
        row.hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
    }
}

/// The ring of the keyboard on the row it is at; a screen reader goes there with it.
pub fn ringed(row: Stateful<Div>, at: bool) -> Stateful<Div> {
    let ink = match at {
        true => theme::color(tk::ColorRole::Accent),
        false => transparent_black(),
    };
    let row = row
        .border_1()
        .border_color(ink)
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Accent)));
    match at {
        true => row.aria_active_descendant(),
        false => row,
    }
}

/// The icon column of a row.
pub fn glyph(glyph: Icon) -> Div {
    div()
        .flex_none()
        .child(icon(glyph, tk::Size::Icon, tk::ColorRole::Muted))
}

/// A row's name: it takes the room that is left and ends in an ellipsis.
pub fn name(text: impl Into<SharedString>) -> Div {
    div()
        .flex_1()
        .min_w_0()
        .overflow_hidden()
        .text_ellipsis()
        .whitespace_nowrap()
        .child(text.into())
}

/// Quiet text at a row's right end.
pub fn note(text: impl Into<SharedString>) -> Div {
    div()
        .flex_none()
        .whitespace_nowrap()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Muted))
        .child(text.into())
}

/// A section's heading inside a panel, as tall as a row: the space and the weight separate sections.
pub fn heading(text: impl Into<SharedString>) -> Div {
    heading_row().child(text.into())
}

fn heading_row() -> Div {
    div()
        .w_full()
        .h(height())
        .flex_none()
        .flex()
        .items_center()
        .px(inset())
        .type_role(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Muted))
}

/// The heading of a section that folds: a caret, the title, and how many rows it holds.
pub fn fold_heading(
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    open: bool,
    count: usize,
) -> Stateful<Div> {
    let caret = if open {
        Icon::CaretDown
    } else {
        Icon::CaretRight
    };
    heading_row()
        .id(id)
        .role(Role::Button)
        .aria_expanded(open)
        .gap(theme::px_space(tk::Space::S))
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        .child(icon(caret, tk::Size::Icon, tk::ColorRole::Muted))
        .child(name(title))
        .children((count > 0).then(|| note(count.to_string())))
}

/// A panel's search field, under its header.
pub fn search(state: &Entity<InputState>) -> Div {
    div()
        .flex_none()
        .w_full()
        .px(inset())
        .py(theme::px_space(tk::Space::S))
        .child(search_field(state).min_w_0())
}

/// A search field with filters beside it. With too little room they go to a line of their own, and the field stays.
pub fn search_with(
    state: &Entity<InputState>,
    filters: impl IntoIterator<Item = AnyElement>,
) -> Div {
    div()
        .flex_none()
        .w_full()
        .px(inset())
        .py(theme::px_space(tk::Space::S))
        .flex()
        .flex_wrap()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(search_field(state).min_w(theme::scaled(tk::dock::SEARCH_MIN)))
        .children(filters)
}

fn search_field(state: &Entity<InputState>) -> Div {
    div()
        .flex_1()
        .debug_selector(|| "panel-search".into())
        .child(Input::new(state).small().prefix(icon(
            Icon::Search,
            tk::Size::IconSmall,
            tk::ColorRole::Faint,
        )))
}

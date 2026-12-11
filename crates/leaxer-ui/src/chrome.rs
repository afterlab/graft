//! Window chrome around the dock: title bar with dock toggles and run controls, the status bar and
//! the overlay sheet used by the narrow layout. Pure view code over the tokens.

use gpui_kit::*;
use leaxer_tokens as tk;

use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// A square icon button: hover = one ladder step up, pressed = one down, active = selection wash.
pub fn icon_button(id: impl Into<ElementId>, glyph: Icon, active: bool, enabled: bool) -> Stateful<Div> {
    let side = theme::px_size(tk::Size::Control);
    let ink = match (enabled, active) {
        (false, _) => tk::ColorRole::Faint,
        (true, true) => tk::ColorRole::Foreground,
        (true, false) => tk::ColorRole::Muted,
    };
    let resting = if active { theme::hsla(tk::selection_wash()) } else { gpui_kit::transparent_black() };
    let button = div()
        .id(id)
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
    if edge_below { base.border_b_1().border_color(line) } else { base.border_t_1().border_color(line) }
}

pub fn title_bar_height() -> Pixels {
    theme::px_size(tk::Size::TitleBar)
}

pub fn status_bar_height() -> Pixels {
    theme::px_size(tk::Size::Control)
}

/// A vertical overlay sheet pinned to one edge of its (relatively positioned) parent.
pub fn sheet(from_right: bool) -> Div {
    let side = div()
        .absolute()
        .top_0()
        .bottom_0()
        .w(px(tk::dock::SHEET_WIDTH))
        .flex()
        .flex_col()
        .bg(theme::color(tk::ColorRole::Surface))
        .elevation(tk::Elevation::Dialog)
        .occlude();
    if from_right {
        side.right_0().border_l_1().border_color(theme::color(tk::ColorRole::Border))
    } else {
        side.left_0().border_r_1().border_color(theme::color(tk::ColorRole::Border))
    }
}

/// Small text label in the status bar.
pub fn status_text(text: impl Into<SharedString>) -> Div {
    div().type_role(tk::TypeRole::Value).text_color(theme::color(tk::ColorRole::Muted)).child(text.into())
}

//! The Preferences controls the run pages share: a labelled switch and a note.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use crate::theme::{self, StyledExt};

/// A switch with its label to the right.
pub(crate) fn switch(id: &'static str, on: bool, label: &'static str) -> Stateful<Div> {
    let knob = div()
        .size(theme::px_size(tk::Size::ToggleKnob))
        .rounded(theme::px_radius(tk::Radius::Full))
        .bg(theme::color(tk::ColorRole::Foreground));
    let inset =
        (theme::px_size(tk::Size::ToggleTrackHeight) - theme::px_size(tk::Size::ToggleKnob)) / 2.0;
    div()
        .id(id)
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .cursor_pointer()
        .child(
            div()
                .w(theme::px_size(tk::Size::ToggleTrackWidth))
                .h(theme::px_size(tk::Size::ToggleTrackHeight))
                .flex_none()
                .px(inset)
                .rounded(theme::px_radius(tk::Radius::Full))
                .bg(theme::color(if on {
                    tk::ColorRole::Accent
                } else {
                    tk::ColorRole::Field
                }))
                .flex()
                .items_center()
                .when(on, |d| d.justify_end())
                .child(knob),
        )
        .child(div().type_role(tk::TypeRole::Ui).child(label))
}

/// A line of small faint text under a control.
pub(crate) fn note(text: &'static str) -> Div {
    div()
        .type_role(tk::TypeRole::UiSmall)
        .text_color(theme::color(tk::ColorRole::Faint))
        .child(text)
}

/// The page's column.
pub(crate) fn page() -> Div {
    div().flex().flex_col().gap(theme::px_space(tk::Space::S))
}

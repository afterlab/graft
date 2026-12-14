//! The pieces every Preferences page is built from: the page heading, a group, a labelled row, a note,
//! a switch, a segmented choice and a copyable block. All read the design tokens.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use crate::theme::{self, StyledExt};
pub use crate::widgets::{section_title, text_button};

/// The window is wider than the Plugins window: a sidebar and long paths sit side by side.
pub const WIDTH_SCALE: f32 = 2.0;

/// The page heading and, when there is one, a short line on what the page is for.
pub fn heading(title: &'static str, blurb: impl Into<SharedString>) -> Div {
    let blurb: SharedString = blurb.into();
    div()
        .flex()
        .flex_col()
        .gap(theme::px_space(tk::Space::Xxs))
        .child(div().type_role(tk::TypeRole::Title).child(title))
        .when(!blurb.is_empty(), |d| d.child(div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(tk::ColorRole::Muted)).child(blurb)))
}

/// A titled group of rows.
pub fn group(title: impl Into<SharedString>) -> Div {
    div().flex().flex_col().gap(theme::px_space(tk::Space::S)).child(section_title(title))
}

/// Small text in a colour role.
pub fn note(text: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div().type_role(tk::TypeRole::UiSmall).text_color(theme::color(ink)).child(text.into())
}

/// A label column and the rest of the row.
pub fn row(label: impl Into<SharedString>, rest: impl IntoElement) -> Div {
    div()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .child(div().w(theme::px_size(tk::Size::SettingsLabelWidth)).flex_none().type_role(tk::TypeRole::Ui).text_color(theme::color(tk::ColorRole::Muted)).child(label.into()))
        .child(div().flex_1().min_w_0().flex().items_center().gap(theme::px_space(tk::Space::S)).child(rest))
}

/// A path or other long value in the mono face, cut with an ellipsis.
pub fn value(text: impl Into<SharedString>) -> Div {
    div().flex_1().min_w_0().overflow_hidden().text_ellipsis().whitespace_nowrap().type_role(tk::TypeRole::Value).child(text.into())
}

/// An on/off switch with its label; the caller adds `on_click`.
pub fn switch(id: impl Into<ElementId>, on: bool, label: impl Into<SharedString>) -> Stateful<Div> {
    let knob = div().size(theme::px_size(tk::Size::ToggleKnob)).rounded(theme::px_radius(tk::Radius::Full)).bg(theme::color(tk::ColorRole::Foreground));
    let inset = (theme::px_size(tk::Size::ToggleTrackHeight) - theme::px_size(tk::Size::ToggleKnob)) / 2.0;
    let track = div()
        .w(theme::px_size(tk::Size::ToggleTrackWidth))
        .h(theme::px_size(tk::Size::ToggleTrackHeight))
        .flex_none()
        .px(inset)
        .rounded(theme::px_radius(tk::Radius::Full))
        .bg(theme::color(if on { tk::ColorRole::Accent } else { tk::ColorRole::Field }))
        .flex()
        .items_center()
        .when(on, |d| d.justify_end())
        .child(knob);
    let label: SharedString = label.into();
    div()
        .id(id)
        .role(Role::Switch)
        .aria_label(label.clone())
        .aria_toggled(if on { Toggled::True } else { Toggled::False })
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .cursor_pointer()
        .child(track)
        .child(div().type_role(tk::TypeRole::Ui).child(label))
}

/// One button of a segmented choice (Ask | Allow, Spline | Angled | Straight).
pub fn segment(id: impl Into<ElementId>, label: &'static str, active: bool) -> Stateful<Div> {
    text_button(id, label, active, true).role(Role::RadioButton).aria_toggled(if active { Toggled::True } else { Toggled::False }).border_1().border_color(theme::color(if active { tk::ColorRole::Accent } else { tk::ColorRole::Border }))
}

/// Text to paste somewhere, in the mono face on a field background, wrapping.
pub fn code(text: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .p(theme::px_space(tk::Space::S))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::Field))
        .border_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .type_role(tk::TypeRole::Value)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(text.into())
}

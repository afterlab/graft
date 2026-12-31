//! Small widgets the panels share on top of the viewer's buttons: chips, a progress bar, a
//! section title, the modal frame and a key/value row. Everything reads the design tokens.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;

use crate::theme::{self, StyledExt};

pub use crate::viewer::ui::{icon_text_button, message, text_button};
pub use graft_types::fs_util::size_label;

/// A small outlined label ("SDXL", "v-pred", "LoCon"); `ink` colours text and outline.
pub fn chip(label: impl Into<SharedString>, ink: tk::ColorRole) -> Div {
    div()
        .flex_none()
        .px(theme::px_space(tk::Space::Xs))
        .rounded(theme::px_radius(tk::Radius::Small))
        .border_1()
        .border_color(theme::hsla(
            tk::color(ink).with_alpha(tk::CHIP_OUTLINE_OPACITY),
        ))
        .text_color(theme::color(ink))
        .type_role(tk::TypeRole::UiSmallStrong)
        .whitespace_nowrap()
        .child(label.into())
}

/// A horizontal progress bar, `fraction` in 0..=1.
pub fn progress_bar(fraction: f32, ink: tk::ColorRole) -> Div {
    let track = div()
        .w_full()
        .h(theme::px_size(tk::Size::ProgressTrack))
        .rounded(theme::px_radius(tk::Radius::Small))
        .bg(theme::color(tk::ColorRole::Field))
        .overflow_hidden();
    track.child(
        div()
            .h_full()
            .w(relative(fraction.clamp(0.0, 1.0)))
            .bg(theme::color(ink)),
    )
}

/// A bold section title. The space around it separates the sections, there is no line.
pub fn section_title(text: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .pb(theme::px_space(tk::Space::Xxs))
        .type_role(tk::TypeRole::UiSmallStrong)
        .text_color(theme::color(tk::ColorRole::Foreground))
        .child(text.into())
}

/// A label (muted) and a value (mono) on one row.
pub fn key_value(label: impl Into<SharedString>, value: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .flex()
        .gap(theme::px_space(tk::Space::S))
        .child(
            div()
                .w(theme::px_size(tk::Size::PropertiesLabelWidth))
                .flex_none()
                .type_role(tk::TypeRole::Ui)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(label.into()),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .type_role(tk::TypeRole::Value)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .child(value.into()),
        )
}

/// What a button is for, which is how it looks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonKind {
    /// The one thing a dialog or a page is for.
    Primary,
    Secondary,
    /// Takes something away for good.
    Danger,
}

/// Makes a button that looks disabled be disabled: no press reaches what its caller put on it, by the pointer or by a
/// screen reader, which also says why nothing happens.
pub fn disabled(button: Stateful<Div>) -> Stateful<Div> {
    button
        .aria_description("Not available now")
        .capture_any_mouse_down(|_, _, cx| cx.stop_propagation())
}

/// An icon beside the words of a [`button`].
pub fn with_icon(
    button: Stateful<Div>,
    glyph: crate::icons::Icon,
    ink: tk::ColorRole,
) -> Stateful<Div> {
    button
        .flex_row_reverse()
        .gap(theme::px_space(tk::Space::Xs))
        .child(crate::icons::icon(glyph, tk::Size::IconSmall, ink))
}

/// A button with a frame: the buttons of dialogs and settings. Tab reaches it, Enter and Space press it.
pub fn button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    kind: ButtonKind,
    enabled: bool,
) -> Stateful<Div> {
    use tk::ColorRole as C;
    let (fill, line, ink) = match kind {
        _ if !enabled => (C::Surface, C::Border, C::Faint),
        ButtonKind::Primary => (C::Accent, C::Accent, C::OnAccent),
        ButtonKind::Secondary => (C::Field, C::BorderHover, C::Foreground),
        ButtonKind::Danger => (C::SurfaceRaised, C::Error, C::Error),
    };
    let resting = tk::color(fill);
    let (id, label): (ElementId, SharedString) = (id.into(), label.into());
    let selector = id.clone();
    div()
        .id(id)
        .debug_selector(move || selector.to_string())
        .role(Role::Button)
        .aria_label(label.clone())
        .h(theme::px_size(tk::Size::Control))
        .flex_none()
        .flex()
        .items_center()
        .justify_center()
        .px(theme::px_space(tk::Space::M))
        .rounded(theme::px_radius(tk::Radius::Medium))
        .border_1()
        .border_color(theme::color(line))
        .bg(theme::color(fill))
        .text_color(theme::color(ink))
        .type_role(tk::TypeRole::Ui)
        .whitespace_nowrap()
        .child(label)
        .when(!enabled, disabled)
        .when(enabled, |b| {
            b.tab_index(0)
                .cursor_pointer()
                .hover(move |s| s.bg(theme::hsla(tk::hover_of(resting))))
                .active(move |s| s.bg(theme::hsla(tk::pressed_of(resting))))
                // On the accent fill an accent line would not show.
                .focus_visible(move |s| {
                    s.border_color(theme::color(match kind {
                        ButtonKind::Primary => C::Foreground,
                        _ => C::AccentHover,
                    }))
                })
        })
}

/// The switch of a setting, called `name` by a screen reader. Tab reaches it, Space and Enter turn it.
pub fn switch(id: impl Into<ElementId>, name: impl Into<SharedString>, on: bool) -> base::Switch {
    let (track, knob) = if on {
        (tk::ColorRole::Accent, tk::ColorRole::OnAccent)
    } else {
        (tk::ColorRole::Field, tk::ColorRole::Muted)
    };
    let inset =
        (theme::px_size(tk::Size::ToggleTrackHeight) - theme::px_size(tk::Size::ToggleKnob)) / 2.0;
    base::Switch::new(id)
        .checked(on)
        .accessibility_label(name)
        .w(theme::px_size(tk::Size::ToggleTrackWidth))
        .h(theme::px_size(tk::Size::ToggleTrackHeight))
        .px(inset)
        .flex()
        .items_center()
        .when(on, |d| d.justify_end())
        .cursor_pointer()
        .rounded(theme::px_radius(tk::Radius::Full))
        .border_1()
        .border_color(theme::color(if on {
            track
        } else {
            tk::ColorRole::BorderHover
        }))
        .bg(theme::color(track))
        .focus_visible(|s| s.border_color(theme::color(tk::ColorRole::Foreground)))
        .child(
            div()
                .size(theme::px_size(tk::Size::ToggleKnob))
                .rounded(theme::px_radius(tk::Radius::Full))
                .bg(theme::color(knob)),
        )
}

/// A dialog frame centred over a scrim that covers its (relatively positioned) parent and takes every
/// pointer event, so nothing underneath can be clicked while it is open.
pub fn modal(id: impl Into<ElementId>, width_scale: f32, body: impl IntoElement) -> Stateful<Div> {
    div()
        .id(id)
        .role(Role::Dialog)
        .absolute()
        .inset_0()
        .flex()
        .items_center()
        .justify_center()
        .bg(theme::hsla(
            tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::SCRIM_OPACITY),
        ))
        .occlude()
        .child(
            div()
                .w(theme::px_size(tk::Size::PanelMinWidth) * width_scale)
                .max_w_full()
                .max_h_full()
                .flex()
                .flex_col()
                .gap(theme::px_space(tk::Space::M))
                .p(theme::px_space(tk::Space::L))
                .rounded(theme::px_radius(tk::Radius::Large))
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .elevation(tk::Elevation::Dialog)
                .text_color(theme::color(tk::ColorRole::Foreground))
                .type_role(tk::TypeRole::Ui)
                .child(body),
        )
}

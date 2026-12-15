//! Small widgets the panels share on top of the viewer's buttons: chips, a progress bar, a
//! section title, the modal frame and a key/value row. Everything reads the design tokens.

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

/// A bold section title with a hairline under it.
pub fn section_title(text: impl Into<SharedString>) -> Div {
    div()
        .w_full()
        .pb(theme::px_space(tk::Space::Xxs))
        .border_b_1()
        .border_color(theme::color(tk::ColorRole::Border))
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

//! The frame around the picker of a model input.

use gpui_kit::*;
use graft_tokens as tk;

use super::picker::ModelPicker;
use crate::theme::{self, StyledExt};

/// The picker at `at` (window coordinates), as high as its list up to a limit, over a transparent catcher that closes it
/// on an outside click.
pub fn picker_popover(
    picker: &Entity<ModelPicker>,
    at: Point<Pixels>,
    on_close: impl Fn(&mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    div()
        .id("model-picker")
        .absolute()
        .inset_0()
        .occlude()
        .on_click(move |_, window, cx| on_close(window, cx))
        .child(
            div()
                .id("model-picker-box")
                .debug_selector(|| "model-picker-box".to_owned())
                .absolute()
                .left(at.x)
                .top(at.y)
                .w(theme::px_size(tk::Size::ModelsDetailWidth))
                .max_h(theme::px_size(tk::Size::ModelsDetailHeight))
                .flex()
                .flex_col()
                .rounded(theme::px_radius(tk::Radius::Large))
                .overflow_hidden()
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .bg(theme::color(tk::ColorRole::SurfaceRaised))
                .elevation(tk::Elevation::Popup)
                .on_click(|_, _, cx| cx.stop_propagation())
                .child(crate::tip::modal("model-picker-mark"))
                .child(picker.clone()),
        )
}

//! The picker popover of the loader nodes: a frame around a [`ModelsPanel`] in picker mode.

use gpui_kit::*;
use graft_tokens as tk;

use super::panel::ModelsPanel;
use crate::theme::{self, StyledExt};

/// The picker popover for loader nodes: a bordered, raised box at `at` (window coordinates) over a
/// transparent catcher that closes it on an outside click.
pub fn picker_popover(
    panel: &Entity<ModelsPanel>,
    at: Point<Pixels>,
    on_close: impl Fn(&mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let on_close = std::rc::Rc::new(on_close);
    let close = on_close.clone();
    div()
        .id("model-picker")
        .absolute()
        .inset_0()
        .occlude()
        .on_click(move |_, window, cx| close(window, cx))
        .child(
            div()
                .id("model-picker-box")
                .absolute()
                .left(at.x)
                .top(at.y)
                .w(theme::px_size(tk::Size::ModelsDetailWidth))
                .h(theme::px_size(tk::Size::ModelsDetailHeight))
                .rounded(theme::px_radius(tk::Radius::Large))
                .overflow_hidden()
                .border_1()
                .border_color(theme::color(tk::ColorRole::BorderHover))
                .elevation(tk::Elevation::Dialog)
                .on_click(|_, _, cx| cx.stop_propagation())
                .child(panel.clone()),
        )
}

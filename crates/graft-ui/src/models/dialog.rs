//! The Models dialog (Window > Models) and the picker popover frame. Both wrap a [`ModelsPanel`]
//! entity, so the list, badges, hashing strip and drag-to-create-loader behave the same everywhere.

use gpui_kit::*;
use graft_tokens as tk;

use super::panel::ModelsPanel;
use crate::chrome::icon_button;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt};

/// The dialog: a floating, non-modal window over the shell (title row with a close button over the
/// full browser). There is deliberately no scrim, so a row can be dragged out of it onto the canvas
/// to create a loader there.
pub fn models_dialog(
    panel: &Entity<ModelsPanel>,
    on_close: impl Fn(&mut Window, &mut App) + 'static,
) -> Stateful<Div> {
    let title = div()
        .flex_none()
        .flex()
        .items_center()
        .gap(theme::px_space(tk::Space::S))
        .px(theme::px_space(tk::Space::M))
        .h(crate::chrome::title_bar_height())
        .border_b_1()
        .border_color(theme::color(tk::ColorRole::Border))
        .child(icon(Icon::Stack, tk::Size::Icon, tk::ColorRole::Muted))
        .child(
            div()
                .flex_1()
                .type_role(tk::TypeRole::Title)
                .child("Models"),
        )
        .child(
            icon_button("models-close", Icon::Close, false, true)
                .on_click(move |_, window, cx| on_close(window, cx)),
        );
    div()
        .id("models-dialog")
        .absolute()
        .right(theme::px_space(tk::Space::L))
        // Below the menu row and the workflow tab row: the tabs' "+" and overflow stay reachable.
        .top(
            crate::chrome::title_bar_height()
                + theme::px_size(tk::Size::TabBar)
                + theme::px_space(tk::Space::S),
        )
        .bottom(crate::chrome::title_bar_height() + theme::px_space(tk::Space::S))
        .w(theme::px_size(tk::Size::ModelsDialogWidth))
        .max_w_full()
        .flex()
        .flex_col()
        .rounded(theme::px_radius(tk::Radius::Large))
        .overflow_hidden()
        .border_1()
        .border_color(theme::color(tk::ColorRole::BorderHover))
        .bg(theme::color(tk::ColorRole::SurfaceRaised))
        .elevation(tk::Elevation::Dialog)
        .occlude()
        .child(title)
        .child(div().flex_1().min_h_0().child(panel.clone()))
}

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

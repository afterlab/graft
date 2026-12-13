//! The floating zoom controls in the canvas's bottom-right corner, above the minimap: zoom out, the
//! zoom percentage (click: back to 100%), zoom in and Fit (the selection, or the whole graph). They
//! run the same commands as the View actions and their shortcuts.

use gpui_kit::prelude::FluentBuilder;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole, zoom};

use super::panes::panel;
use super::view::CanvasView;
use crate::chrome::icon_button;
use crate::icons::Icon;
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// A text button with the icon buttons' recipe (hover one ladder step up, pressed one down).
fn text_button(id: &'static str, label: impl Into<SharedString>) -> Stateful<Div> {
    div()
        .id(id)
        .h(px_size(Size::Control))
        .px(px_space(Space::S))
        .flex()
        .items_center()
        .justify_center()
        .rounded(px_radius(Radius::Small))
        .cursor_pointer()
        .type_role(TypeRole::Value)
        .text_color(theme::color(ColorRole::Foreground))
        .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        .active(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
        .child(label.into())
}

impl CanvasView {
    /// One zoom step in or out about the canvas centre (two wheel steps).
    pub(super) fn zoom_step(&mut self, zoom_in: bool, cx: &mut Context<Self>) {
        let step = zoom::WHEEL_STEP * zoom::WHEEL_STEP;
        self.zoom_by(if zoom_in { step } else { 1.0 / step }, cx);
    }

    pub(super) fn zoom_reset(&mut self, cx: &mut Context<Self>) {
        let z = self.viewport.zoom;
        self.zoom_by(1.0 / z, cx);
    }

    pub(super) fn zoom_controls_element(&self, cx: &mut Context<Self>) -> AnyElement {
        let percent = format!("{:.0}%", self.viewport.zoom * 100.0);
        let gap = px_space(Space::S);
        let narrow = self.canvas_narrow();
        // The controls keep their place whether or not the minimap is drawn yet (an empty workflow has none).
        let above_minimap = if self.minimap_room() { px_size(Size::MinimapHeight) + gap } else { Pixels::ZERO };
        div()
            .absolute()
            .right(px_space(Space::M))
            .bottom(px_space(Space::M) + above_minimap)
            .child(
                panel()
                    .flex()
                    .items_center()
                    .gap(px_space(Space::Xxs))
                    .child(icon_button("zoom-out", Icon::Minus, false, true).on_click(cx.listener(|this, _, _, cx| this.zoom_step(false, cx))))
                    // A fixed width: the buttons beside the percentage stay put as its digits change.
                    .child(text_button("zoom-reset", percent).w(px_size(Size::ZoomPercent)).on_click(cx.listener(|this, _, _, cx| this.zoom_reset(cx))))
                    .child(icon_button("zoom-in", Icon::Plus, false, true).on_click(cx.listener(|this, _, _, cx| this.zoom_step(true, cx))))
                    .child(text_button("zoom-fit", "Fit").type_role(TypeRole::Ui).on_click(cx.listener(|this, _, _, cx| this.fit(cx))))
                    // A narrow canvas keeps the controls short: Snap stays in the View menu.
                    .when(!narrow, |d| {
                        let on = self.settings.snap_to_grid;
                        d.child(
                            text_button("zoom-snap", "Snap")
                                .type_role(TypeRole::Ui)
                                .border_1()
                                .border_color(theme::color(if on { ColorRole::Accent } else { ColorRole::Border }))
                                .text_color(theme::color(if on { ColorRole::Accent } else { ColorRole::Muted }))
                                .when(on, |d| d.bg(theme::hsla(tk::selection_wash())))
                                .on_click(cx.listener(|this, _, _, cx| this.toggle_snap(cx))),
                        )
                    }),
            )
            .into_any_element()
    }
}

//! The zoom controls in the canvas's bottom-right corner, above the minimap, in the canvas's quiet style
//! (no box): Snap to Grid and Fit as small icon buttons, then the zoom percentage with a chevron that opens
//! the zoom menu (zoom in and out, 100 %, Fit, Snap to Grid, the minimap). They run the same commands as the
//! View actions and their shortcuts.

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::prelude::FluentBuilder;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Size, Space, TypeRole, zoom};

use super::view::CanvasView;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space};

/// A quiet button: no box until hovered (one ladder step up), a little darker while pressed.
fn quiet(id: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .h(px_size(Size::Control))
        .min_w(px_size(Size::Control))
        .px(px_space(Space::Xs))
        .flex()
        .items_center()
        .justify_center()
        .gap(px_space(Space::Xxs))
        .rounded(px_radius(Radius::Small))
        .cursor_pointer()
        .hover(|s| s.bg(theme::hsla(tk::surface(2, tk::State::Normal))))
        .active(|s| s.bg(theme::hsla(tk::surface(1, tk::State::Normal))))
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
        let snap = self.settings.snap_to_grid;
        div()
            .absolute()
            .right(px_space(Space::M))
            .bottom(px_space(Space::M) + above_minimap)
            .flex()
            .items_center()
            .gap(px_space(Space::Xs))
            // A narrow canvas keeps the controls short: Snap stays in the View menu and the zoom menu.
            .when(!narrow, |d| {
                d.child(
                    quiet("zoom-snap")
                        .child(icon(Icon::Grid, Size::Icon, if snap { ColorRole::Accent } else { ColorRole::Muted }))
                        .tooltip(move |window, cx| Tooltip::new(if snap { "Snap to grid: on" } else { "Snap to grid: off" }).build(window, cx))
                        .on_click(cx.listener(|this, _, _, cx| this.toggle_snap(cx))),
                )
            })
            .child(
                quiet("zoom-fit")
                    .child(icon(Icon::Fit, Size::Icon, ColorRole::Muted))
                    .tooltip(|window, cx| Tooltip::new("Zoom to fit (F)").build(window, cx))
                    .on_click(cx.listener(|this, _, _, cx| this.fit(cx))),
            )
            .child(
                quiet("zoom-menu")
                    .type_role(TypeRole::Value)
                    .text_color(theme::color(ColorRole::Foreground))
                    // A fixed width: the buttons beside the percentage stay put as its digits change.
                    .child(div().w(px_size(Size::ZoomPercent)).flex().justify_end().child(percent))
                    .child(icon(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
                    .on_click(cx.listener(|this, e: &ClickEvent, window, cx| this.open_zoom_menu(e.position(), window, cx))),
            )
            .into_any_element()
    }
}

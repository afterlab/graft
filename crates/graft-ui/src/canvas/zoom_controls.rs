//! The zoom controls: one box like the Run widget's (same background, radius, shadow and height), as wide as the
//! minimap and on its outer side (below it in the bottom corners, above it in the top corners; alone in its
//! corner when no minimap shows). Snap to Grid and Fit as small icon buttons, then the zoom percentage with a
//! chevron that opens the zoom menu (zoom in and out, 100 %, Fit, Snap to Grid, the minimap). They run the same
//! commands as the View actions and their shortcuts. The box can be dragged to another corner (the minimap
//! follows it).

use gpui_kit::component::tooltip::Tooltip;
use gpui_kit::*;
use graft_tokens::{
    self as tk, ColorRole, Radius, Size, Space, TypeRole, canvas::run_pill as pill, zoom,
};

use super::run_dock::RunDock;
use super::view::CanvasView;
use super::widgets;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space, scaled};

/// A quiet button: no box until hovered (one ladder step up), a little darker while pressed.
fn quiet(id: &'static str) -> Stateful<Div> {
    div()
        .id(id)
        .h(scaled(pill::STEP))
        .min_w(scaled(pill::STEP))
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
        let Some(bounds) = self.shared.bounds.get() else { return };
        self.zoom_eased(bounds.center(), if zoom_in { zoom::NOTCH } else { 1.0 / zoom::NOTCH }, cx);
    }

    pub(super) fn zoom_reset(&mut self, cx: &mut Context<Self>) {
        let z = self.viewport.zoom;
        self.zoom_by(1.0 / z, cx);
    }

    /// The controls box in its place beside the minimap (as wide as it, as high as the Run widget), with the
    /// places it can be dragged to while it is dragged.
    pub(super) fn zoom_controls_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        if !self.settings.controls_shown {
            return None;
        }
        let canvas = self.canvas_bounds()?;
        let group = self.group_geometry(canvas)?;
        let rect = group.controls?;
        let percent = format!("{:.0}%", self.viewport.zoom * 100.0);
        let snap = self.settings.snap_to_grid;
        let drag = self.group_press.filter(|p| p.moved);
        let at = drag.map_or(rect.origin, |p| p.at - p.grab) - canvas.origin;
        let targets: Vec<(bool, Bounds<Pixels>)> = match drag {
            Some(p) => {
                let near = self.nearest_group_corner(p.center(rect.size), canvas);
                RunDock::CORNERS
                    .into_iter()
                    .filter(|c| self.minimap_place_offered(*c))
                    .filter_map(|c| {
                        widgets::group(canvas, c, self.minimap_shown(), true)
                            .map(|g| (c == near, g.bounds))
                    })
                    .collect()
            }
            None => Vec::new(),
        };
        let radius = px_radius(Radius::Medium);
        let mut root = div().absolute().inset_0();
        for (lit, r) in targets {
            let at = r.origin - canvas.origin;
            let accent = theme::color(ColorRole::Accent);
            root = root.child(
                div()
                    .absolute()
                    .left(at.x)
                    .top(at.y)
                    .w(r.size.width)
                    .h(r.size.height)
                    .rounded(radius)
                    .border_2()
                    .border_color(if lit {
                        accent
                    } else {
                        theme::color(ColorRole::Border).opacity(pill::TARGET_ALPHA * 2.0)
                    })
                    .bg(accent.opacity(if lit { pill::TARGET_ALPHA } else { 0.0 })),
            );
        }
        let origin = rect.origin;
        let bar = div()
            .id("zoom-controls")
            .occlude()
            .absolute()
            .left(at.x)
            .top(at.y)
            .w(rect.size.width)
            .h(rect.size.height)
            .px(scaled(pill::PAD))
            .flex()
            .items_center()
            .justify_between()
            .rounded(radius)
            .bg(theme::color(ColorRole::SurfaceRaised))
            .border_1()
            .border_color(theme::color(ColorRole::Border))
            .elevation(tk::Elevation::Popup)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    this.group_eaten = false;
                    this.group_press = Some(widgets::Press::new(e.position, origin));
                    cx.notify();
                }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(scaled(pill::GAP))
                    .child(
                        quiet("zoom-snap")
                            .child(icon(
                                Icon::Grid,
                                Size::Icon,
                                if snap {
                                    ColorRole::Accent
                                } else {
                                    ColorRole::Muted
                                },
                            ))
                            .tooltip(move |window, cx| {
                                Tooltip::new(if snap {
                                    "Snap to grid: on"
                                } else {
                                    "Snap to grid: off"
                                })
                                .build(window, cx)
                            })
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !std::mem::take(&mut this.group_eaten) {
                                    this.toggle_snap(cx)
                                }
                            })),
                    )
                    .child(
                        quiet("zoom-fit")
                            .child(icon(Icon::Fit, Size::Icon, ColorRole::Muted))
                            .tooltip(|window, cx| Tooltip::new("Zoom to fit (F)").build(window, cx))
                            .on_click(cx.listener(|this, _, _, cx| {
                                if !std::mem::take(&mut this.group_eaten) {
                                    this.fit(cx)
                                }
                            })),
                    ),
            )
            .child(
                quiet("zoom-menu")
                    .type_role(TypeRole::Value)
                    .text_color(theme::color(ColorRole::Foreground))
                    // A fixed width: the buttons beside the percentage stay put as its digits change.
                    .child(
                        div()
                            .w(px_size(Size::ZoomPercent))
                            .flex()
                            .justify_end()
                            .child(percent),
                    )
                    .child(icon(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
                    .on_click(cx.listener(|this, e: &ClickEvent, window, cx| {
                        if !std::mem::take(&mut this.group_eaten) {
                            this.open_zoom_menu(e.position(), window, cx)
                        }
                    })),
            );
        Some(
            root.child(bar)
                .children(self.group_press.is_some().then(|| {
                    widgets::tracker(
                        cx.weak_entity(),
                        CanvasView::group_move,
                        CanvasView::group_release,
                    )
                }))
                .into_any_element(),
        )
    }

    fn group_move(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        if self.group_press.as_mut().is_some_and(|p| p.follow(at)) {
            cx.notify();
        }
    }

    /// Let go: a drag snaps the group to the nearest corner it may take; the click it would make is eaten.
    fn group_release(&mut self, _at: Point<Pixels>, cx: &mut Context<Self>) {
        let Some(p) = self.group_press.take() else {
            return;
        };
        self.group_eaten = p.moved;
        if let (true, Some(canvas)) = (p.moved, self.canvas_bounds())
            && let Some(rect) = self.group_geometry(canvas).and_then(|g| g.controls)
        {
            let corner = self.nearest_group_corner(p.center(rect.size), canvas);
            self.set_minimap_place(corner, cx);
        }
        cx.notify();
    }

    /// The offered corner whose controls box is nearest to `center`.
    fn nearest_group_corner(&self, center: Point<Pixels>, canvas: Bounds<Pixels>) -> RunDock {
        let dist = |c: RunDock| {
            widgets::group(canvas, c, false, true)
                .and_then(|g| g.controls)
                .map_or(f32::MAX, |r| {
                    let (dx, dy) = (
                        f32::from(r.center().x - center.x),
                        f32::from(r.center().y - center.y),
                    );
                    dx * dx + dy * dy
                })
        };
        RunDock::CORNERS
            .into_iter()
            .filter(|c| self.minimap_place_offered(*c))
            .min_by(|a, b| dist(*a).total_cmp(&dist(*b)))
            .unwrap_or(self.minimap_place())
    }
}

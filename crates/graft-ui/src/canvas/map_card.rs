//! The minimap card: the map over a bar with the switches of the map and of Snap to Grid, Fit, and the zoom. One card
//! that looks and behaves like the Run widget beside it. It is a view of its own: the canvas tells it when something it
//! shows is different (`CanvasView::map_changed`), and nothing else of the window is drawn for it.
//!
//! On the map the frame is dragged from where it is taken; a press elsewhere brings the view there; a click on a running
//! or failed node goes to it. The bar drags the card to another corner, the card's inner corner resizes it.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Elevation, Radius, Size, Space, TypeRole, canvas::minimap as mm, canvas::run_pill as pill, zoom};
use std::rc::Rc;

use super::minimap::{Look, Plan};
use super::run_dock::RunDock;
use super::view::CanvasView;
use super::viewport::Viewport;
use super::widgets::{Group, Press, drop_places, tracker};
use crate::actions;
use crate::icons::{Icon, icon};
use crate::theme::{self, StyledExt, px_radius, px_size, px_space, scaled};

/// The buttons of the bar, in their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Button {
    Map,
    Snap,
    Fit,
    Out,
    Percent,
    In,
}

impl Button {
    const ALL: [Button; 6] = [Button::Map, Button::Snap, Button::Fit, Button::Out, Button::Percent, Button::In];

    fn id(self) -> &'static str {
        match self {
            Button::Map => "zoom-map",
            Button::Snap => "zoom-snap",
            Button::Fit => "zoom-fit",
            Button::Out => "zoom-out",
            Button::Percent => "zoom-menu",
            Button::In => "zoom-in",
        }
    }
}

/// What the pointer rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Over {
    Button(Button),
    Node(u32),
}

enum Drag {
    /// The view is dragged on the map. `goes`: the node a press without a drag goes to.
    View { from: Point<Pixels>, start: Viewport, centre: Point<f32>, goes: Option<u32>, moved: bool },
    /// The card's corner: where it was taken and the size (design px) then.
    Size { from: Point<Pixels>, start: [f32; 2] },
    /// The bar: the card goes to another corner.
    Card(Press),
}

/// What the canvas has for the card, read once per frame.
struct Shown {
    group: Group,
    canvas: Bounds<Pixels>,
    corner: RunDock,
    plan: Option<Rc<Plan>>,
    view: Viewport,
    selected: std::collections::HashSet<u32>,
    map_on: bool,
    snap: bool,
    peek: bool,
    fit: SharedString,
    fitted: bool,
}

pub struct MapCard {
    canvas: WeakEntity<CanvasView>,
    map_focus: FocusHandle,
    bar_focus: [FocusHandle; 6],
    /// The pointer is over the card: its corner shows that it can be dragged.
    hot: bool,
    /// The pointer is over the frame of the view.
    on_view: bool,
    /// What the pointer is on, and once it rested there: its hint shows.
    over: Option<Over>,
    hint: bool,
    hints: u64,
    drag: Option<Drag>,
    /// The drag that just ended ate the click its release would make.
    eaten: bool,
    /// How often it was drawn.
    #[cfg(test)]
    pub(super) drawn: usize,
    _watch: [Subscription; 2],
}

impl MapCard {
    pub fn new(canvas: &Entity<CanvasView>, cx: &mut Context<Self>) -> Self {
        let follow = cx.observe(canvas, |_, canvas, cx| {
            if canvas.update(cx, |c, _| c.map_changed()) {
                cx.notify();
            }
        });
        // Before the canvas' own shortcuts: the arrows move nodes there.
        let me = cx.weak_entity();
        let keys = cx.intercept_keystrokes(move |e, window, cx| {
            if me.update(cx, |this, cx| this.key(&e.keystroke, window, cx)).unwrap_or(false) {
                cx.stop_propagation();
            }
        });
        let stop = |cx: &mut Context<Self>| cx.focus_handle().tab_stop(true);
        Self {
            canvas: canvas.downgrade(),
            map_focus: stop(cx),
            bar_focus: std::array::from_fn(|_| stop(cx)),
            hot: false,
            on_view: false,
            over: None,
            hint: false,
            hints: 0,
            drag: None,
            eaten: false,
            #[cfg(test)]
            drawn: 0,
            _watch: [follow, keys],
        }
    }

    #[cfg(test)]
    pub(super) fn bar_focus(&self, at: usize) -> FocusHandle {
        self.bar_focus[at].clone()
    }

    /// The hint that shows.
    #[cfg(test)]
    pub(super) fn said(&self, cx: &mut Context<Self>) -> Option<String> {
        let (over, shown) = (self.over.filter(|_| self.hint)?, self.shown(cx)?);
        self.words(over, &shown, cx).map(|(name, _)| name.to_string())
    }

    fn shown(&self, cx: &mut Context<Self>) -> Option<Shown> {
        let shown = self.canvas.update(cx, |c, _| {
            let (group, canvas) = (c.map_card_geometry()?, c.canvas_bounds()?);
            let next = c.next_fit(canvas);
            let fitted = next.is_none_or(|(to, _)| c.viewport.near(&to));
            let name = if next.is_some_and(|(_, selection)| selection) { "Zoom to Selection" } else { "Zoom to Fit" };
            Some(Shown {
                plan: group.minimap.and_then(|m| c.map_plan(m.size)),
                group,
                canvas,
                corner: c.minimap_place(),
                view: c.viewport,
                selected: c.sel.nodes.clone(),
                map_on: c.map_shown(),
                snap: c.settings.snap_to_grid,
                peek: c.map_peeks(),
                fit: if fitted { "Everything is in view".into() } else { crate::frame::hint(name, &actions::FitView).into() },
                fitted,
            })
        });
        shown.ok().flatten()
    }

    // ----- the map -----

    /// The place of a window point on the map.
    fn on_map(shown: &Shown, at: Point<Pixels>) -> Option<Point<f32>> {
        let r = shown.group.minimap?;
        Some(point(f32::from(at.x - r.left()), f32::from(at.y - r.top())))
    }

    fn press_map(&mut self, e: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        self.hush(cx);
        window.focus(&self.map_focus, cx);
        let Some(shown) = self.shown(cx) else { return };
        let (Some(plan), Some(at)) = (shown.plan.clone(), Self::on_map(&shown, e.position)) else { return };
        let node = plan.node_at(at);
        let start = shown.view;
        if e.click_count >= 2 {
            self.drag = None;
            self.canvas
                .update(cx, |c, cx| match node {
                    Some(ix) => c.jump_to_node(ix, cx),
                    None => c.fit_everything(cx),
                })
                .ok();
            return;
        }
        let goes = node.filter(|ix| plan.look(*ix).is_some_and(Look::stands_out));
        let inside = plan.view(shown.view.visible(shown.canvas)).is_none_or(|v| v.contains(&at));
        let centre = if inside { start.center } else { plan.graph_at(at) };
        if !inside && goes.is_none() {
            self.canvas.update(cx, |c, cx| c.jump(Viewport { center: centre, ..start }, cx)).ok();
        }
        self.drag = Some(Drag::View { from: e.position, start, centre, goes, moved: false });
        cx.notify();
    }

    /// The wheel over the map zooms about the place under the pointer.
    fn wheel(&mut self, e: &ScrollEvent, window: &Window, cx: &mut Context<Self>) {
        cx.stop_propagation();
        let lines = match e.delta {
            ScrollDelta::Lines(d) => d.y,
            ScrollDelta::Pixels(d) => f32::from(d.y) / f32::from(window.line_height()),
        };
        let Some(shown) = self.shown(cx) else { return };
        let (Some(plan), Some(at)) = (&shown.plan, Self::on_map(&shown, e.position)) else { return };
        let anchor = shown.view.to_screen(plan.graph_at(at), shown.canvas);
        self.canvas.update(cx, |c, cx| c.zoom_eased(anchor, zoom::WHEEL_STEP.powf(lines), cx)).ok();
    }

    /// The pointer moves over the map without a button.
    fn rest_on_map(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        if self.drag.is_some() {
            return;
        }
        let Some(shown) = self.shown(cx) else { return };
        let (Some(plan), Some(at)) = (&shown.plan, Self::on_map(&shown, at)) else { return };
        let on_view = plan.view(shown.view.visible(shown.canvas)).is_some_and(|v| v.contains(&at));
        if self.on_view != on_view {
            self.on_view = on_view;
            cx.notify();
        }
        self.point_at(plan.node_at(at).map(Over::Node), cx);
    }

    // ----- drags -----

    fn drag_move(&mut self, at: Point<Pixels>, cx: &mut Context<Self>) {
        let units = match &self.drag {
            Some(Drag::View { .. }) => self.shown(cx).and_then(|s| s.plan).map(|p| p.units()),
            _ => None,
        };
        let corner = self.canvas.read_with(cx, |c, _| c.minimap_place()).unwrap_or_default();
        match &mut self.drag {
            Some(Drag::View { from, centre, moved, .. }) => {
                let d = at - *from;
                *moved |= f32::from(d.x).hypot(f32::from(d.y)) >= tk::size(Size::DragThreshold);
                if let (true, Some(units)) = (*moved, units) {
                    let to = point(centre.x + f32::from(d.x) * units, centre.y + f32::from(d.y) * units);
                    self.canvas.update(cx, |c, cx| c.centre_on(to, cx)).ok();
                }
            }
            Some(Drag::Size { from, start }) => {
                let one = f32::from(scaled(1.0));
                let (dx, dy) = (f32::from(at.x - from.x) / one, f32::from(at.y - from.y) / one);
                // The inner corner: away from the canvas' corner is larger.
                let (h, v) = corner.anchor();
                let size = [start[0] - dx * f32::from(h), start[1] - dy * f32::from(v)];
                self.canvas.update(cx, |c, cx| c.set_map_size(size, false, cx)).ok();
            }
            Some(Drag::Card(press)) => {
                if press.follow(at) {
                    self.hush(cx);
                    cx.notify();
                }
            }
            None => {}
        }
    }

    fn drag_end(&mut self, _at: Point<Pixels>, cx: &mut Context<Self>) {
        match self.drag.take() {
            Some(Drag::View { goes: Some(node), moved: false, .. }) => {
                self.canvas.update(cx, |c, cx| c.jump_to_node(node, cx)).ok();
            }
            Some(Drag::Size { .. }) => {
                self.canvas.update(cx, |c, cx| c.set_map_size(c.settings.minimap_size, true, cx)).ok();
            }
            Some(Drag::Card(press)) => {
                self.eaten = press.moved;
                if let (true, Some(bar)) = (press.moved, self.shown(cx).and_then(|s| s.group.controls)) {
                    self.canvas
                        .update(cx, |c, cx| {
                            let Some(canvas) = c.canvas_bounds() else { return };
                            let corner = c.nearest_group_corner(press.center(bar.size), canvas);
                            c.set_minimap_place(corner, cx);
                        })
                        .ok();
                }
            }
            _ => {}
        }
        cx.notify();
    }

    // ----- keyboard -----

    fn key(&mut self, key: &Keystroke, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let (name, m) = (key.key.as_str(), key.modifiers);
        if name == "escape" && self.cancel(cx) {
            return true;
        }
        let bar = self.bar_focus.iter().position(|f| f.is_focused(window));
        let on_map = self.map_focus.is_focused(window);
        if (bar.is_none() && !on_map) || m.control || m.platform || m.alt {
            return false;
        }
        if name == "escape" {
            self.canvas
                .update(cx, |c, cx| {
                    c.end_peek(cx);
                    window.focus(&c.focus, cx);
                })
                .ok();
            return true;
        }
        let way = match name {
            "left" => (-1.0, 0.0),
            "right" => (1.0, 0.0),
            "up" => (0.0, -1.0),
            "down" => (0.0, 1.0),
            _ => (0.0, 0.0),
        };
        if let Some(at) = bar {
            if way == (0.0, 0.0) || m.shift {
                return false;
            }
            let next = at as i32 + (way.0 + way.1) as i32;
            if let Some(next) = usize::try_from(next).ok().and_then(|n| self.bar_focus.get(n)).cloned() {
                window.focus(&next, cx);
                cx.notify();
            }
            return true;
        }
        let done = self.canvas.update(cx, |c, cx| match name {
            _ if way != (0.0, 0.0) && m.shift => {
                let [w, h] = c.settings.minimap_size;
                c.set_map_size([w + way.0 * mm::SIZE_STEP, h - way.1 * mm::SIZE_STEP], true, cx);
                true
            }
            _ if way != (0.0, 0.0) => {
                if let Some(canvas) = c.canvas_bounds() {
                    let seen = c.viewport.visible(canvas).size;
                    let to = point(c.viewport.center.x + way.0 * seen.width / 4.0, c.viewport.center.y + way.1 * seen.height / 4.0);
                    c.jump(Viewport { center: to, ..c.viewport }, cx);
                }
                true
            }
            "+" | "=" | "-" => {
                c.zoom_step(name != "-", cx);
                true
            }
            "enter" => {
                c.fit_everything(cx);
                true
            }
            _ => false,
        });
        done.unwrap_or(false)
    }

    /// Escape while something is dragged: it is as it was.
    fn cancel(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(drag) = self.drag.take() else { return false };
        match drag {
            Drag::View { start, .. } => {
                self.canvas
                    .update(cx, |c, cx| {
                        c.viewport = start;
                        cx.notify();
                    })
                    .ok();
            }
            Drag::Size { start, .. } => {
                self.canvas.update(cx, |c, cx| c.set_map_size(start, false, cx)).ok();
            }
            Drag::Card(_) => {}
        }
        cx.notify();
        true
    }

    // ----- hints -----

    fn point_at(&mut self, over: Option<Over>, cx: &mut Context<Self>) {
        if self.over == over {
            return;
        }
        self.hush(cx);
        self.over = over;
        if over.is_none() {
            return;
        }
        let turn = self.hints;
        cx.spawn(async move |this, cx| {
            cx.background_executor().timer(pill::HINT_DELAY).await;
            this.update(cx, |this, cx| {
                if this.hints == turn {
                    this.hint = true;
                    cx.notify();
                }
            })
            .ok();
        })
        .detach();
    }

    fn hush(&mut self, cx: &mut Context<Self>) {
        self.hints += 1;
        self.over = None;
        if std::mem::take(&mut self.hint) {
            cx.notify();
        }
    }

    /// The words of a hint: what it is about, and what is said of it.
    fn words(&self, over: Over, shown: &Shown, cx: &mut Context<Self>) -> Option<(SharedString, Option<String>)> {
        let node = match over {
            Over::Button(which) => {
                let text = match which {
                    Button::Map => crate::frame::hint(if shown.map_on { "Hide Minimap" } else { "Show Minimap" }, &actions::ToggleMinimap),
                    Button::Snap => crate::frame::hint(if shown.snap { "Snap to Grid is on" } else { "Snap to Grid is off" }, &actions::ToggleSnap),
                    Button::Fit => shown.fit.to_string(),
                    Button::Out => crate::frame::hint("Zoom Out", &actions::ZoomOut),
                    Button::In => crate::frame::hint("Zoom In", &actions::ZoomIn),
                    Button::Percent => "Zoom and view".to_owned(),
                };
                return Some((text.into(), None));
            }
            Over::Node(ix) => ix,
        };
        let look = shown.plan.as_ref()?.look(node)?;
        self.canvas
            .update(cx, |c, _| {
                let tag = c.activity().nodes.get(&node).map(|v| v.tag.to_string());
                let title = c.shared.graph.borrow().nodes.get(node as usize)?.title.clone();
                let state = match (look, tag) {
                    (Look::Failed, _) => Some("failed · click to go there".to_owned()),
                    (Look::Running(_), Some(tag)) if tag.contains('/') => Some(format!("running {tag} · click to go there")),
                    (Look::Running(_), _) => Some("running · click to go there".to_owned()),
                    (Look::Done, Some(tag)) => Some(format!("done in {tag}")),
                    (_, tag) => tag,
                };
                Some((title, state))
            })
            .ok()
            .flatten()
    }

    fn hint_element(&self, over: Over, shown: &Shown, cx: &mut Context<Self>) -> Option<AnyElement> {
        let (name, state) = self.words(over, shown, cx)?;
        let label = card()
            .debug_selector(|| "minimap-hint".to_owned())
            .rounded(px_radius(Radius::Small))
            .px(px_space(Space::S))
            .py(px_space(Space::Xxs))
            .type_role(TypeRole::UiSmall)
            .whitespace_nowrap()
            .flex()
            .gap(px_space(Space::Xs))
            .child(name)
            .children(state.map(|s| div().text_color(theme::color(ColorRole::Muted)).child(s)));
        let (h, v) = shown.corner.anchor();
        let wide = shown.group.bounds.size.width;
        // A card that reaches the canvas' other edge has no room beyond it: the hint stands beside its bar.
        let card_at = shown.group.bounds;
        let free = if v > 0 { card_at.top() - shown.canvas.top() } else { shown.canvas.bottom() - card_at.bottom() };
        if free < scaled(pill::HINT_GAP) + px_size(Size::Control) {
            let beside = div().absolute().h(scaled(pill::ROW)).flex().items_center();
            let place = beside
                .map(|d| if v > 0 { d.bottom_0() } else { d.top_0() })
                .map(|d| if h > 0 { d.right(wide + scaled(pill::HINT_GAP)) } else { d.left(wide + scaled(pill::HINT_GAP)) });
            return Some(place.child(label).into_any_element());
        }
        // Beyond the card, so that it covers nothing of it; at the canvas' edge it ends with the card.
        let beyond = shown.group.bounds.size.height + scaled(pill::HINT_GAP);
        let strip = scaled(pill::HINT_STRIP);
        let middle = match over {
            Over::Button(b) => self.middle_of(b, wide),
            Over::Node(_) if h > 0 => wide,
            Over::Node(_) => Pixels::ZERO,
        };
        let ends = if h > 0 { wide - middle } else { middle } < scaled(mm::BUTTON[0] * 3.0);
        let place = div()
            .absolute()
            .flex()
            .map(|d| match (ends, h > 0) {
                (true, true) => d.right(-scaled(pill::HAIRLINE)),
                (true, false) => d.left(-scaled(pill::HAIRLINE)),
                _ => d.w(strip).justify_center().left(middle - strip / 2.0),
            })
            .map(|d| if v > 0 { d.bottom(beyond) } else { d.top(beyond) });
        Some(place.child(label).into_any_element())
    }

    /// Where the middle of a button is, from the card's left edge.
    fn middle_of(&self, which: Button, wide: Pixels) -> Pixels {
        let (button, percent, gap) = sizes(wide);
        let start = scaled(pill::HAIRLINE + pill::PAD);
        let left = |n: f32| start + (button + gap) * n + button / 2.0;
        match which {
            Button::Map => left(0.0),
            Button::Snap => left(1.0),
            Button::Fit => left(2.0),
            Button::In => wide - left(0.0),
            Button::Percent => wide - start - button - gap - percent / 2.0,
            Button::Out => wide - start - button - gap - percent - gap - button / 2.0,
        }
    }

    // ----- drawing -----

    fn button(&self, which: Button, name: impl Into<SharedString>, lit: bool, wide: Pixels, cx: &mut Context<Self>) -> Stateful<Div> {
        let id = which.id();
        // One step up from what it rests on.
        let hover = if lit { theme::hsla(tk::menu_highlight(false)) } else { theme::color(ColorRole::Field) };
        div()
            .id(id)
            .debug_selector(move || id.to_owned())
            .track_focus(&self.bar_focus[which as usize])
            .role(Role::Button)
            .aria_label(name)
            .flex_none()
            .w(sizes(wide).0)
            .h(scaled(mm::BUTTON[1]))
            .flex()
            .items_center()
            .justify_center()
            .rounded(px_radius(Radius::Small))
            .border_1()
            .border_color(theme::color(ColorRole::Accent).opacity(0.0))
            .focus_visible(|s| s.border_color(theme::color(ColorRole::Accent)))
            .cursor_pointer()
            .hover(move |s| s.bg(hover))
            .active(|s| s.bg(theme::hsla(tk::menu_highlight(true))))
            .on_mouse_down(MouseButton::Left, |_, window, _| window.prevent_default())
            .on_hover(cx.listener(move |this, over: &bool, _, cx| {
                let me = Some(Over::Button(which));
                match *over {
                    true => this.point_at(me, cx),
                    // The next button hears of the pointer before the last one loses it.
                    false if this.over == me => this.point_at(None, cx),
                    false => {}
                }
            }))
    }

    /// The bar's press: what a click on a button does, unless it ended a drag.
    fn pressed(&mut self, which: Button, window: &mut Window, cx: &mut Context<Self>) {
        if std::mem::take(&mut self.eaten) {
            return;
        }
        self.hush(cx);
        let card = self.shown(cx).map(|s| (s.group.bounds, s.corner));
        self.canvas
            .update(cx, |c, cx| match which {
                Button::Map => c.toggle_minimap(cx),
                Button::Snap => c.toggle_snap(cx),
                Button::Fit => c.fit(cx),
                Button::Out => c.zoom_step(false, cx),
                Button::In => c.zoom_step(true, cx),
                Button::Percent => {
                    let Some((card, corner)) = card else { return };
                    c.open_zoom_menu(card, corner.anchor(), window, cx);
                }
            })
            .ok();
    }

    fn bar(&self, shown: &Shown, cx: &mut Context<Self>) -> Stateful<Div> {
        let wide = shown.group.bounds.size.width;
        let (_, percent, gap) = sizes(wide);
        let press = |which: Button| cx.listener(move |this: &mut Self, _: &ClickEvent, window, cx| this.pressed(which, window, cx));
        let presses = Button::ALL.map(press);
        let [on_map, on_snap, on_fit, on_out, on_percent, on_in] = presses;
        // A switch that is on has a box around it, so that its colour is not the only sign.
        let switch = |d: Stateful<Div>, on: bool, sign: Icon| {
            d.aria_toggled(if on { Toggled::True } else { Toggled::False })
                .when(on, |d| d.bg(theme::color(ColorRole::Field)).border_color(theme::color(ColorRole::BorderHover)))
                .child(icon(sign, Size::Icon, if on { ColorRole::Foreground } else { ColorRole::Muted }))
        };
        let map = switch(self.button(Button::Map, "Minimap", shown.map_on, wide, cx), shown.map_on, Icon::Minimap).on_click(on_map);
        let snap = switch(self.button(Button::Snap, "Snap to Grid", shown.snap, wide, cx), shown.snap, Icon::Magnet).on_click(on_snap);
        let fit = self
            .button(Button::Fit, shown.fit.clone(), false, wide, cx)
            .child(icon(Icon::Fit, Size::Icon, ColorRole::Muted).when(shown.fitted, |d| d.opacity(pill::DISABLED_ALPHA)))
            .on_click(on_fit);
        let zoom = shown.view.zoom;
        let step = |which: Button, name: &'static str, sign: Icon, ends: bool, cx: &mut Context<Self>| {
            let sign = icon(sign, Size::Icon, ColorRole::Foreground).when(ends, |d| d.opacity(pill::DISABLED_ALPHA));
            self.button(which, name, false, wide, cx).child(sign)
        };
        let out = step(Button::Out, "Zoom Out", Icon::Minus, zoom <= zoom::MIN, cx).on_click(on_out);
        let into = step(Button::In, "Zoom In", Icon::Plus, zoom >= zoom::MAX, cx).on_click(on_in);
        let shown_zoom = format!("{:.0}%", zoom * 100.0);
        let menu = self
            .button(Button::Percent, format!("Zoom {shown_zoom}, more"), false, wide, cx)
            .w(percent)
            .gap(px_space(Space::Xxs))
            .type_role(TypeRole::Value)
            .text_color(theme::color(ColorRole::Foreground))
            .child(shown_zoom)
            .child(icon(Icon::CaretDown, Size::IconSmall, ColorRole::Muted))
            .on_click(on_percent);
        let at = shown.group.bounds.origin;
        let held = matches!(self.drag, Some(Drag::Card(p)) if p.moved);
        div()
            .id("zoom-controls")
            .debug_selector(|| "zoom-controls".to_owned())
            .role(Role::Group)
            .aria_label("Zoom and minimap")
            .flex_none()
            .w_full()
            .h(scaled(pill::ROW))
            .px(scaled(pill::PAD))
            .flex()
            .items_center()
            .gap(gap)
            .when(held, |d| d.cursor(CursorStyle::ClosedHand))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    this.eaten = false;
                    this.drag = Some(Drag::Card(Press::new(e.position, at)));
                    cx.notify();
                }),
            )
            .child(map)
            // In a low canvas there is room for the first alone.
            .when(wide >= scaled(mm::BUTTON[0] * 6.0), |d| d.children([snap, fit]).child(div().flex_1()).children([out, menu, into]))
    }

    fn map(&self, shown: &Shown, plan: Rc<Plan>, area: Bounds<Pixels>, window: &Window, cx: &mut Context<Self>) -> Stateful<Div> {
        let held = matches!(self.drag, Some(Drag::View { .. }));
        let view = plan.view(shown.view.visible(shown.canvas)).map(|v| (v, held));
        let runs = plan.count(|l| matches!(l, Look::Running(_)));
        let failed = plan.count(|l| l == Look::Failed);
        let goes = matches!(self.over, Some(Over::Node(ix)) if plan.look(ix).is_some_and(Look::stands_out));
        let mut name = format!("Minimap, {}", super::labels::plural(plan.made.looks.len(), "node"));
        for (n, what) in [(runs, "running"), (failed, "failed")] {
            if n > 0 {
                name += &format!(", {n} {what}");
            }
        }
        let selected = shown.selected.clone();
        // The card's hairline is outside.
        let round = px_radius(Radius::Medium) - scaled(pill::HAIRLINE);
        let (below, bar) = (shown.corner.anchor().1 < 0, shown.group.controls.is_some());
        div()
            .id("minimap")
            .debug_selector(|| "minimap".to_owned())
            .track_focus(&self.map_focus)
            .role(Role::Image)
            .aria_label(name)
            .aria_description("Arrows move the view, plus and minus zoom, Enter shows everything, Shift and arrows resize the map")
            .relative()
            .flex_none()
            .w_full()
            .h(area.size.height)
            .bg(theme::color(ColorRole::SurfaceSunken))
            .map(|d| if below && bar { d } else { d.rounded_tl(round).rounded_tr(round) })
            .map(|d| if below || !bar { d.rounded_bl(round).rounded_br(round) } else { d })
            .cursor(match (held, goes, self.on_view) {
                (true, ..) => CursorStyle::ClosedHand,
                (_, true, _) => CursorStyle::PointingHand,
                (.., true) => CursorStyle::OpenHand,
                _ => CursorStyle::Arrow,
            })
            .on_mouse_down(MouseButton::Left, cx.listener(|this, e: &MouseDownEvent, window, cx| this.press_map(e, window, cx)))
            .on_mouse_move(cx.listener(|this, e: &MouseMoveEvent, _, cx| this.rest_on_map(e.position, cx)))
            .on_hover(cx.listener(|this, over: &bool, _, cx| {
                if !over && matches!(this.over, Some(Over::Node(_))) {
                    this.point_at(None, cx);
                }
            }))
            .on_scroll(cx.listener(|this, e: &ScrollEvent, window, cx| this.wheel(e, window, cx)))
            .child(canvas(|_, _, _| (), move |bounds, (), window, _| window.with_content_mask(Some(ContentMask { bounds }), |window| plan.paint(window, bounds, view, &selected))).size_full())
            // The keyboard's ring, as on the buttons: only when it came by keyboard.
            .when(self.map_focus.is_focused(window) && window.last_input_was_keyboard(), |d| {
                d.child(div().absolute().inset_0().border_1().rounded(round).border_color(theme::color(ColorRole::Accent)))
            })
            .child(self.grip(shown, cx))
    }

    /// The card's inner corner, which resizes it.
    fn grip(&self, shown: &Shown, cx: &mut Context<Self>) -> Stateful<Div> {
        let (h, v) = shown.corner.anchor();
        let held = matches!(self.drag, Some(Drag::Size { .. }));
        let ink = theme::color(if held { ColorRole::Foreground } else { ColorRole::Muted });
        let (long, line, off) = (scaled(mm::GRIP_LINE), scaled(pill::HAIRLINE), scaled(pill::PAD));
        let corner = |d: Div| {
            let d = if h > 0 { d.left(off) } else { d.right(off) };
            if v > 0 { d.top(off) } else { d.bottom(off) }
        };
        div()
            .id("minimap-size")
            .debug_selector(|| "minimap-size".to_owned())
            .absolute()
            .size(scaled(mm::GRIP))
            .map(|d| if h > 0 { d.left_0() } else { d.right_0() })
            .map(|d| if v > 0 { d.top_0() } else { d.bottom_0() })
            .cursor(if h * v > 0 { CursorStyle::ResizeUpLeftDownRight } else { CursorStyle::ResizeUpRightDownLeft })
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, e: &MouseDownEvent, _, cx| {
                    cx.stop_propagation();
                    this.hush(cx);
                    let Ok(Some(size)) = this.canvas.read_with(cx, |c, _| Some(c.map_size(c.canvas_bounds()?))) else { return };
                    if e.click_count >= 2 {
                        this.canvas.update(cx, |c, cx| c.set_map_size(mm::SIZE, true, cx)).ok();
                        return;
                    }
                    this.drag = Some(Drag::Size { from: e.position, start: size });
                    cx.notify();
                }),
            )
            .when(self.hot || held, |d| d.child(corner(div().absolute().w(long).h(line).bg(ink))).child(corner(div().absolute().w(line).h(long).bg(ink))))
    }
}

/// A button's width, the percentage's and the space between two, in a card this wide.
fn sizes(wide: Pixels) -> (Pixels, Pixels, Pixels) {
    match wide < scaled(mm::NARROW) {
        true => (scaled(mm::BUTTON_NARROW), scaled(mm::PERCENT_NARROW), scaled(mm::GAP_NARROW)),
        false => (scaled(mm::BUTTON[0]), scaled(mm::PERCENT), scaled(pill::GAP)),
    }
}

/// The surface of the Run widget's cards.
fn card() -> Div {
    div().bg(theme::color(ColorRole::SurfaceRaised)).border_1().border_color(theme::color(ColorRole::Border)).rounded(px_radius(Radius::Medium)).elevation(Elevation::Popup)
}

impl Render for MapCard {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        #[cfg(test)]
        {
            self.drawn += 1;
        }
        let Some(shown) = self.shown(cx) else { return div().into_any_element() };
        let r = shown.group.bounds;
        let map = shown.group.minimap.zip(shown.plan.clone()).map(|(area, plan)| self.map(&shown, plan, area, window, cx));
        let bar = shown.group.controls.map(|_| self.bar(&shown, cx));
        let line = (map.is_some() && bar.is_some()).then(|| div().flex_none().w_full().h(scaled(pill::HAIRLINE)).bg(theme::color(ColorRole::Border)));
        let press = match &self.drag {
            Some(Drag::Card(press)) if press.moved => Some(*press),
            _ => None,
        };
        let offset = press.map_or(Point::default(), |p| p.at - p.grab - r.origin);
        // The bar's middle decides the corner.
        let middle = |p: Press| shown.group.controls.map(|b| p.at - p.grab + (b.center() - r.origin));
        let places = press.and_then(middle).and_then(|at| self.canvas.read_with(cx, |c, _| c.map_places(at)).ok()).unwrap_or_default();
        let body = card()
            .id("minimap-card")
            .debug_selector(|| "minimap-card".to_owned())
            .occlude()
            .absolute()
            .left(offset.x)
            .top(offset.y)
            .w(r.size.width)
            .h(r.size.height)
            .flex()
            .flex_col()
            .on_hover(cx.listener(|this, over: &bool, _, cx| {
                this.hot = *over;
                if !over {
                    this.on_view = false;
                }
                cx.notify();
            }))
            .on_scroll(|_, _, cx| cx.stop_propagation())
            .when(shown.peek, |d| {
                d.on_mouse_down_out(cx.listener(|this, _, _, cx| {
                    this.canvas.update(cx, |c, cx| c.end_peek(cx)).ok();
                }))
            })
            .map(|d| match shown.corner.anchor().1 > 0 {
                true => d.children(map).children(line).children(bar),
                false => d.children(bar).children(line).children(map),
            });
        let hint = self.over.filter(|_| self.hint && self.drag.is_none()).and_then(|over| self.hint_element(over, &shown, cx));
        div()
            .size_full()
            .relative()
            .text_color(theme::color(ColorRole::Foreground))
            .type_role(TypeRole::Ui)
            .children(drop_places(places, r.origin))
            .child(body)
            .children(hint)
            .children(self.drag.is_some().then(|| tracker(cx.weak_entity(), MapCard::drag_move, MapCard::drag_end)))
            .into_any_element()
    }
}

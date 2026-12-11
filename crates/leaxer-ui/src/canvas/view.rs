//! `CanvasView`: the graph panel's view. Owns the viewport, the widget cache and pointer state,
//! builds the live cards (every visible node at full detail; at compact detail the node under the
//! pointer, holding focus or being dragged) and the select option list, and hands everything to
//! `CanvasElement`.

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use leaxer_tokens::{self as tk, Size, zoom};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

use super::card::{self, CardCtx};
use super::controls::{Key, RowActions, WidgetCache, WidgetSet, WidgetState};
use super::element::{CanvasElement, Shared};
use super::geometry;
use super::index::GridIndex;
use super::model::{CanvasGraph, Side, Socket, Value, WidgetKind, slider_value};
use super::overlay::FrameStats;
use super::rem_zoom::RemZoom;
use super::select_menu::{self, Menu, MenuKey, MenuView};
use super::viewport::{Lod, Viewport};
use super::wires;
use super::{fixture, probe};
use crate::actions::{self, ctx};

/// Canvas start-up options (the dev launcher's flags).
#[derive(Clone, Debug)]
pub struct CanvasOptions {
    /// Load the synthetic 1,200-node fixture.
    pub fixture: bool,
    pub zoom: Option<f32>,
    /// Centre the view on this node id.
    pub center: Option<String>,
    pub widgets: WidgetSet,
    pub overlay: bool,
    /// Pan continuously (overlay readings while the view moves).
    pub auto_pan: bool,
    /// Print the overlay readings to stdout once a second.
    pub frame_log: bool,
    /// Print screen positions of the probed nodes' controls, value and focus changes and option lists.
    pub probe: bool,
}

impl Default for CanvasOptions {
    fn default() -> Self {
        Self {
            fixture: false,
            zoom: None,
            center: None,
            widgets: WidgetSet::Rem,
            overlay: false,
            auto_pan: false,
            frame_log: false,
            probe: false,
        }
    }
}

enum Drag {
    None,
    Pan { last: Point<Pixels> },
    Slider { key: Key },
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Hover {
    node: Option<u32>,
    socket: Option<Socket>,
    wire: Option<u32>,
}

pub struct CanvasView {
    shared: Shared,
    viewport: Viewport,
    options: CanvasOptions,
    widgets: WidgetCache,
    actions: RowActions,
    drag: Drag,
    hover: Hover,
    focus: FocusHandle,
    pending_fit: bool,
    pan_origin: Option<(Instant, Point<f32>)>,
    probed: Option<(Bounds<Pixels>, Viewport)>,
    /// The focused card field last printed by `--probe` (outer None: nothing printed yet).
    probed_focus: Option<Option<Key>>,
    /// The open option list of a select trigger, if any.
    menu: Option<Menu>,
}

impl CanvasView {
    pub fn new(options: CanvasOptions, cx: &mut Context<Self>) -> Self {
        let graph = if options.fixture { fixture::build() } else { CanvasGraph::default() };
        let nodes = GridIndex::build(graph.nodes.iter().map(geometry::node_bounds));
        let wire_bounds: Vec<Bounds<f32>> = graph.wires.iter().map(|w| wires::bounds(&wires::points(&graph, w))).collect();
        let wire_index = GridIndex::build(wire_bounds.iter().copied());
        let mut viewport = Viewport { zoom: options.zoom.unwrap_or(1.0).clamp(zoom::MIN, zoom::MAX), ..Viewport::default() };
        let centred = options.center.as_deref().and_then(|id| graph.find(id));
        if let Some(ix) = centred {
            viewport.center = geometry::node_bounds(&graph.nodes[ix as usize]).center();
        }
        let pending_fit = centred.is_none() && options.zoom.is_none() && !graph.is_empty();
        let mut stats = FrameStats::default();
        stats.widgets = options.widgets.name();
        let weak = cx.entity().downgrade();
        let weak_down = weak.clone();
        let weak_menu = weak.clone();
        let actions = RowActions {
            set: Rc::new(move |key, value, window, cx| {
                weak.update(cx, |v, cx| v.set_value(key, value, window, cx)).ok();
            }),
            slider_down: Rc::new(move |key, at, window, cx| {
                weak_down.update(cx, |v, cx| v.begin_slider(key, at, window, cx)).ok();
            }),
            tracks: Rc::new(RefCell::new(HashMap::new())),
            open_menu: Rc::new(move |key, window, cx| {
                weak_menu.update(cx, |v, cx| v.toggle_menu(key, window, cx)).ok();
            }),
            menu_open: Rc::new(Cell::new(None)),
        };
        let shared = Shared {
            graph: Rc::new(RefCell::new(graph)),
            nodes: Rc::new(nodes),
            wires: Rc::new(wire_index),
            wire_bounds: Rc::new(wire_bounds),
            stats: Rc::new(RefCell::new(stats)),
            bounds: Rc::new(Cell::new(None)),
            drawn_wires: Rc::new(RefCell::new(Vec::new())),
        };
        Self {
            shared,
            viewport,
            options,
            widgets: WidgetCache::default(),
            actions,
            drag: Drag::None,
            hover: Hover::default(),
            focus: cx.focus_handle(),
            pending_fit,
            pan_origin: None,
            probed: None,
            probed_focus: None,
            menu: None,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.shared.graph.borrow().is_empty()
    }

    fn content_bounds(&self) -> Option<Bounds<f32>> {
        let graph = self.shared.graph.borrow();
        graph.nodes.iter().map(geometry::node_bounds).reduce(|a, b| a.union(&b))
    }

    // ----- values -----

    /// Set a row's value from a control, mirror it into the row's widget entity and log it.
    fn set_value(&mut self, key: Key, value: Value, window: &mut Window, cx: &mut Context<Self>) {
        let kind = {
            let mut graph = self.shared.graph.borrow_mut();
            let row = &mut graph.nodes[key.0 as usize].inputs[key.1 as usize];
            row.value = value.clone();
            row.widget.clone()
        };
        match (self.widgets.get(key).cloned(), kind.as_ref()) {
            (Some(WidgetState::Input(s)), Some(kind)) => {
                let text = value.display(Some(kind));
                s.update(cx, |s, cx| s.set_value(text, window, cx));
            }
            (Some(WidgetState::Slider(s)), _) => s.update(cx, |s, cx| s.set_value(value.as_f64() as f32, window, cx)),
            _ => {}
        }
        self.log_value(key);
        cx.notify();
    }

    fn log_value(&self, key: Key) {
        if self.options.probe {
            let graph = self.shared.graph.borrow();
            let node = &graph.nodes[key.0 as usize];
            let row = &node.inputs[key.1 as usize];
            println!("value {}.{} = {}", node.id, row.port.name, row.value.display(row.widget.as_ref()));
        }
    }

    fn begin_slider(&mut self, key: Key, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.drag = Drag::Slider { key };
        self.slide(key, at, window, cx);
    }

    /// Map a pointer x on a slider's track to its value (snapped to the step).
    fn slide(&mut self, key: Key, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let Some(track) = self.actions.tracks.borrow().get(&key).copied() else { return };
        let kind = self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget.clone();
        let Some(WidgetKind::Slider { min, max, step }) = kind else { return };
        let half = tk::size(Size::SliderHandle) * self.viewport.zoom / 2.0;
        let travel = (f32::from(track.size.width) - 2.0 * half).max(1.0);
        let v = slider_value((f32::from(at.x - track.origin.x) - half) / travel, min, max, step);
        if self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].value != Value::Float(v) {
            self.set_value(key, Value::Float(v), window, cx);
        }
    }

    // ----- option list -----

    /// Open the option list of a select row, or close it when it is already open.
    fn toggle_menu(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) {
        if self.menu.as_ref().is_some_and(|m| m.key == key) {
            self.close_menu(window, cx);
            return;
        }
        let current = match self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].value {
            Value::Choice(i) => i,
            _ => 0,
        };
        let menu = Menu { key, highlight: current, viewport: self.viewport, focus: cx.focus_handle() };
        window.focus(&menu.focus, cx);
        self.menu = Some(menu);
        self.actions.menu_open.set(Some(key));
        if self.options.probe {
            self.probe_menu();
        }
        cx.notify();
    }

    fn close_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.menu.take().is_some() {
            self.actions.menu_open.set(None);
            window.focus(&self.focus, cx);
            cx.notify();
        }
    }

    /// A press outside the open list closes it, except on its own trigger, whose click toggles.
    fn dismiss_menu(&mut self, at: Point<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let on_trigger = match (self.menu.as_ref(), self.shared.bounds.get()) {
            (Some(m), Some(canvas)) => self.trigger_bounds(m.key, canvas).contains(&at),
            _ => false,
        };
        if !on_trigger {
            self.close_menu(window, cx);
        }
    }

    fn pick(&mut self, choice: usize, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(key) = self.menu.as_ref().map(|m| m.key) {
            self.close_menu(window, cx);
            self.set_value(key, Value::Choice(choice), window, cx);
        }
    }

    fn select_options(&self, key: Key) -> Option<Rc<[SharedString]>> {
        match &self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget {
            Some(WidgetKind::Select { options }) => Some(options.clone()),
            _ => None,
        }
    }

    fn menu_key(&mut self, e: &KeyDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        let Some(key) = self.menu.as_ref().map(|m| m.key) else { return };
        let count = self.select_options(key).map_or(0, |o| o.len());
        match select_menu::key_of(e) {
            MenuKey::Close => self.close_menu(window, cx),
            MenuKey::Move(d) if count > 0 => {
                if let Some(menu) = self.menu.as_mut() {
                    menu.highlight = (menu.highlight as isize + d).rem_euclid(count as isize) as usize;
                }
                cx.notify();
            }
            MenuKey::Pick => {
                let choice = self.menu.as_ref().map_or(0, |m| m.highlight);
                self.pick(choice, window, cx);
            }
            _ => return,
        }
        cx.stop_propagation();
    }

    /// The trigger of a select row on screen.
    fn trigger_bounds(&self, key: Key, canvas: Bounds<Pixels>) -> Bounds<Pixels> {
        let graph = self.shared.graph.borrow();
        self.viewport.rect_to_screen(geometry::control_rect(&graph.nodes[key.0 as usize], key.1 as usize), canvas)
    }

    /// `--probe`: where the open list's options are, so evidence scripts can click one.
    fn probe_menu(&self) {
        let (Some(menu), Some(canvas)) = (self.menu.as_ref(), self.shared.bounds.get()) else { return };
        let (at, width) = select_menu::placement(self.trigger_bounds(menu.key, canvas));
        let pitch = select_menu::row_height();
        let first = at.y + select_menu::first_row_centre();
        let items = self.select_options(menu.key).map_or(0, |o| o.len());
        let r = |v: Pixels| f32::from(v).round() as i32;
        println!("probe menu key={}.{} items={items} x={} y0={} pitch={}", menu.key.0, menu.key.1, r(at.x + width / 2.0), r(first), r(pitch));
    }

    fn menu_element(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        let menu = self.menu.as_ref()?;
        let canvas = self.shared.bounds.get()?;
        let options = self.select_options(menu.key)?;
        let current = match self.shared.graph.borrow().nodes[menu.key.0 as usize].inputs[menu.key.1 as usize].value {
            Value::Choice(i) => i,
            _ => 0,
        };
        let (a, b, c) = (cx.entity().downgrade(), cx.entity().downgrade(), cx.entity().downgrade());
        Some(select_menu::render(MenuView {
            menu,
            options: &options,
            current,
            trigger: self.trigger_bounds(menu.key, canvas),
            pick: Rc::new(move |i, window, cx| {
                a.update(cx, |v, cx| v.pick(i, window, cx)).ok();
            }),
            key_down: Rc::new(move |e, window, cx| {
                b.update(cx, |v, cx| v.menu_key(e, window, cx)).ok();
            }),
            dismiss: Rc::new(move |at, window, cx| {
                c.update(cx, |v, cx| v.dismiss_menu(at, window, cx)).ok();
            }),
        }))
    }

    // ----- pointer -----

    pub(super) fn on_scroll(&mut self, e: &ScrollEvent, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        if self.options.probe {
            println!("scroll {:?}", e.delta);
        }
        match e.delta {
            ScrollDelta::Lines(d) => self.viewport.zoom_about(e.position, zoom::WHEEL_STEP.powf(d.y), canvas),
            ScrollDelta::Pixels(d) if e.modifiers.secondary(cx) => {
                let lines = f32::from(d.y) / f32::from(window.line_height());
                self.viewport.zoom_about(e.position, zoom::WHEEL_STEP.powf(lines), canvas);
            }
            ScrollDelta::Pixels(d) => self.viewport.pan_by(d),
        }
        cx.stop_propagation();
        cx.notify();
    }

    pub(super) fn on_down(&mut self, e: &MouseDownEvent, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        // Middle drag pans anywhere, over cards too; a left drag pans only from empty canvas (A3's
        // gesture machine gives it to the marquee). Node hits come from geometry, not hitboxes.
        let over_node = self.hit(e.position, canvas).node.is_some();
        let pan = match e.button {
            MouseButton::Middle => true,
            MouseButton::Left => !over_node,
            _ => false,
        };
        if pan {
            self.drag = Drag::Pan { last: e.position };
        }
        // A middle-button pan leaves focus where it is, so a card field keeps its focus (and its
        // widget entity, which the cache never evicts while focused) while the view moves away.
        // Preventing the default also stops the focusable ancestors taking focus on this press.
        if e.button == MouseButton::Middle {
            window.prevent_default();
        } else if !over_node {
            window.focus(&self.focus, cx);
        }
    }

    pub(super) fn on_move(&mut self, e: &MouseMoveEvent, canvas: Bounds<Pixels>, over: bool, window: &mut Window, cx: &mut Context<Self>) {
        match self.drag {
            Drag::Pan { last } => {
                self.viewport.pan_by(e.position - last);
                self.drag = Drag::Pan { last: e.position };
                cx.notify();
            }
            Drag::Slider { key } => self.slide(key, e.position, window, cx),
            Drag::None => {
                let hover = if over { self.hit(e.position, canvas) } else { Hover::default() };
                if hover != self.hover {
                    self.hover = hover;
                    cx.notify();
                }
            }
        }
    }

    pub(super) fn on_up(&mut self, _: &MouseUpEvent, cx: &mut Context<Self>) {
        if !matches!(self.drag, Drag::None) {
            self.drag = Drag::None;
            cx.notify();
        }
    }

    /// What the pointer is over: the topmost node, a socket within its hit radius, else a wire.
    fn hit(&self, at: Point<Pixels>, canvas: Bounds<Pixels>) -> Hover {
        let graph = self.shared.graph.borrow();
        let p = self.viewport.to_graph(at, canvas);
        let reach = tk::size(Size::SnapRadius);
        let near = Bounds::new(point(p.x - reach, p.y - reach), size(2.0 * reach, 2.0 * reach));
        let candidates = self.shared.nodes.query(near);
        let node = candidates.iter().rev().copied().find(|i| geometry::node_bounds(&graph.nodes[*i as usize]).contains(&p));
        let socket_r = tk::size(Size::NodeSocketHit) / 2.0;
        let socket = (Lod::for_zoom(self.viewport.zoom) != Lod::Silhouette)
            .then(|| {
                candidates.iter().find_map(|&i| {
                    let n = &graph.nodes[i as usize];
                    let outs = (0..n.outputs.len()).map(|k| (Side::Output, k));
                    let ins = (0..n.inputs.len()).map(|k| (Side::Input, k));
                    outs.chain(ins).find_map(|(side, k)| {
                        let a = geometry::socket_anchor(n, side, k);
                        ((a.x - p.x).hypot(a.y - p.y) <= socket_r).then_some(Socket { node: i, side, index: k as u16 })
                    })
                })
            })
            .flatten();
        let wire = if node.is_some() || socket.is_some() {
            None
        } else {
            let limit = tk::size(Size::NodeLinkHit) / 2.0 / self.viewport.zoom;
            self.shared
                .drawn_wires
                .borrow()
                .iter()
                .map(|&i| (i, wires::distance(&wires::points(&graph, &graph.wires[i as usize]), p)))
                .filter(|(_, d)| *d <= limit)
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .map(|(i, _)| i)
        };
        Hover { node, socket, wire }
    }

    // ----- keyboard -----

    fn zoom_by(&mut self, factor: f32, cx: &mut Context<Self>) {
        if let Some(b) = self.shared.bounds.get() {
            self.viewport.zoom_about(b.center(), factor, b);
            cx.notify();
        }
    }

    fn fit(&mut self, cx: &mut Context<Self>) {
        if let (Some(content), Some(b)) = (self.content_bounds(), self.shared.bounds.get()) {
            self.viewport = Viewport::fit(content, b);
            cx.notify();
        }
    }

    // ----- frame -----

    /// Advance the automatic pan: a circle around the starting centre at a constant screen speed.
    fn advance_auto_pan(&mut self) {
        let (start, origin) = *self.pan_origin.get_or_insert((Instant::now(), self.viewport.center));
        let radius = tk::size(Size::NodeCardWidth) * 8.0;
        let angle = start.elapsed().as_secs_f32() * tk::canvas::AUTO_PAN_SPEED / (radius * self.viewport.zoom);
        self.viewport.center = point(origin.x + radius * (angle.cos() - 1.0), origin.y + radius * angle.sin());
    }

    /// Nodes that get a live card at the compact level of detail: the one under the pointer, the
    /// one whose field holds focus, the one whose slider is being dragged and the one whose option
    /// list is open. Every other node there stays painted, without widget entities.
    fn live_at_compact(&self, window: &Window, cx: &App) -> Vec<u32> {
        let mut live: Vec<u32> = [
            self.hover.node,
            self.widgets.focused_key(window, cx).map(|k| k.0),
            match self.drag {
                Drag::Slider { key } => Some(key.0),
                _ => None,
            },
            self.menu.as_ref().map(|m| m.key.0),
        ]
        .into_iter()
        .flatten()
        .collect();
        live.sort_unstable();
        live.dedup();
        live
    }

    fn build_cards(&mut self, bounds: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) -> Vec<(u32, RemZoom)> {
        let lod = Lod::for_zoom(self.viewport.zoom);
        if lod == Lod::Silhouette {
            return Vec::new();
        }
        let vis = self.viewport.visible(bounds);
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        let on_screen = |i: &u32| geometry::node_bounds(&graph.nodes[*i as usize]).intersects(&vis);
        let ids: Vec<u32> = match lod {
            Lod::Full => self.shared.nodes.query(vis).into_iter().filter(on_screen).collect(),
            _ => self.live_at_compact(window, cx).into_iter().filter(on_screen).collect(),
        };
        let ctx = CardCtx { graph: &graph, set: self.options.widgets, actions: &self.actions, hovered: self.hover.node };
        self.widgets.begin_frame();
        let cards = ids.into_iter().map(|ix| (ix, RemZoom::new(self.viewport.zoom, card::card(&ctx, ix, &mut self.widgets, window, cx)))).collect();
        self.widgets.evict(window, cx);
        self.shared.stats.borrow_mut().entities = (self.widgets.len(), self.widgets.evicted());
        cards
    }
}

impl Render for CanvasView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let started = Instant::now();
        let changed = self.widgets.sync(&mut self.shared.graph.borrow_mut(), cx);
        for key in changed {
            self.log_value(key);
        }
        for (field, text) in self.widgets.stale_fields(&self.shared.graph.borrow(), window, cx) {
            field.update(cx, |s, cx| s.set_value(text, window, cx));
        }
        let bounds = self.shared.bounds.get();
        if let Some(b) = bounds.filter(|_| self.pending_fit) {
            self.pending_fit = false;
            if let Some(content) = self.content_bounds() {
                self.viewport = Viewport::fit(content, b);
            }
        }
        if self.options.auto_pan {
            self.advance_auto_pan();
        }
        // The option list follows no pan or zoom: any view change closes it.
        if self.menu.as_ref().is_some_and(|m| m.viewport != self.viewport) {
            self.close_menu(window, cx);
        }
        if let Some(b) = bounds.filter(|b| self.options.probe && self.probed != Some((*b, self.viewport))) {
            self.probed = Some((b, self.viewport));
            probe::print(&self.shared.graph.borrow(), &self.viewport, b, self.options.widgets);
        }
        let cards = bounds.map(|b| self.build_cards(b, window, cx)).unwrap_or_default();
        if self.options.probe {
            let now = self.widgets.focused_key(window, cx);
            if self.probed_focus.is_none_or(|before| before != now) {
                probe::focus(&self.shared.graph.borrow(), now, self.probed_focus.flatten(), &self.widgets);
                self.probed_focus = Some(now);
            }
        }
        let empty = self.is_empty();
        let element = CanvasElement {
            view: cx.entity(),
            shared: self.shared.clone(),
            viewport: self.viewport,
            cards,
            hovered_wire: self.hover.wire,
            hovered_socket: self.hover.socket,
            overlay: self.options.overlay,
            animate: self.options.auto_pan,
            frame_log: self.options.frame_log,
            started,
        };
        div()
            .id("canvas-view")
            .key_context(ctx::CANVAS)
            .track_focus(&self.focus)
            .size_full()
            .relative()
            .on_action(cx.listener(|this, _: &actions::ZoomIn, _, cx| this.zoom_by(zoom::WHEEL_STEP * zoom::WHEEL_STEP, cx)))
            .on_action(cx.listener(|this, _: &actions::ZoomOut, _, cx| this.zoom_by(1.0 / (zoom::WHEEL_STEP * zoom::WHEEL_STEP), cx)))
            .on_action(cx.listener(|this, _: &actions::ZoomReset, _, cx| {
                let z = this.viewport.zoom;
                this.zoom_by(1.0 / z, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::FitView, _, cx| this.fit(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleFrameOverlay, _, cx| {
                this.options.overlay = !this.options.overlay;
                cx.notify();
            }))
            .when(!empty, |d| d.child(element))
            .children(self.menu_element(cx))
            .when(empty, |d| d.child(super::empty_state()))
    }
}

impl Focusable for CanvasView {
    fn focus_handle(&self, _: &App) -> FocusHandle {
        self.focus.clone()
    }
}

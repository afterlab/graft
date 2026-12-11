//! `CanvasElement`: one GPUI element that paints the whole canvas: grid, frames, wires batched
//! per colour, reroutes, nodes at their level of detail (full-detail cards laid out through the
//! rem-zoom wrapper), sockets and the frame-time overlay. Culling goes through the grid indices;
//! input goes to the canvas view.

use gpui_kit::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::Instant;

use super::geometry;
use super::index::GridIndex;
use super::model::{CanvasGraph, Socket};
use super::overlay::{Counts, FrameStats};
use super::paint;
use super::rem_zoom::RemZoom;
use super::view::CanvasView;
use super::viewport::{Lod, Viewport};
use super::wires::{self, WireBatch};

/// Shared between the view and its element across frames.
#[derive(Clone)]
pub struct Shared {
    pub graph: Rc<RefCell<CanvasGraph>>,
    pub nodes: Rc<GridIndex>,
    pub wires: Rc<GridIndex>,
    pub wire_bounds: Rc<Vec<Bounds<f32>>>,
    pub stats: Rc<RefCell<FrameStats>>,
    /// The canvas bounds of the last prepaint (window coordinates).
    pub bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    /// Wires drawn last frame (hover hit-testing looks only at these).
    pub drawn_wires: Rc<RefCell<Vec<u32>>>,
}

pub struct CanvasElement {
    pub view: Entity<CanvasView>,
    pub shared: Shared,
    pub viewport: Viewport,
    pub cards: Vec<(u32, RemZoom)>,
    pub hovered_wire: Option<u32>,
    pub hovered_socket: Option<Socket>,
    pub overlay: bool,
    pub animate: bool,
    pub frame_log: bool,
    /// When the view began building this frame (cards included): the overlay's "canvas" time.
    pub started: Instant,
}

pub struct Prepaint {
    hitbox: Hitbox,
    nodes: Vec<u32>,
    wires: Vec<u32>,
    started: Instant,
}

impl Element for CanvasElement {
    type RequestLayoutState = ();
    type PrepaintState = Prepaint;

    fn id(&self) -> Option<ElementId> {
        Some("leaxer-canvas".into())
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, window: &mut Window, cx: &mut App) -> (LayoutId, ()) {
        let mut style = Style::default();
        style.size.width = relative(1.).into();
        style.size.height = relative(1.).into();
        (window.request_layout(style, [], cx), ())
    }

    fn prepaint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), window: &mut Window, cx: &mut App) -> Prepaint {
        let started = self.started;
        if self.shared.bounds.get() != Some(bounds) {
            // The view chose its cards for other bounds: draw this frame, rebuild for the next.
            self.shared.bounds.set(Some(bounds));
            cx.notify(self.view.entity_id());
        }
        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);
        let vp = self.viewport;
        let vis = vp.visible(bounds);
        let graph = self.shared.graph.borrow();
        let nodes: Vec<u32> =
            self.shared.nodes.query(vis).into_iter().filter(|i| geometry::node_bounds(&graph.nodes[*i as usize]).intersects(&vis)).collect();
        let wire_bounds = &self.shared.wire_bounds;
        let wires: Vec<u32> = self.shared.wires.query(vis).into_iter().filter(|i| wire_bounds[*i as usize].intersects(&vis)).collect();
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            for (ix, card) in &mut self.cards {
                let r = vp.rect_to_screen(geometry::node_bounds(&graph.nodes[*ix as usize]), bounds);
                card.prepaint(r, window, cx);
            }
        });
        Prepaint { hitbox, nodes, wires, started }
    }

    fn paint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), state: &mut Prepaint, window: &mut Window, cx: &mut App) {
        let vp = self.viewport;
        let lod = Lod::for_zoom(vp.zoom);
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        let mut counts = Counts { nodes_total: graph.nodes.len(), wires_total: graph.wires.len(), ..Counts::default() };
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            paint::grid(window, bounds, &vp);
            let vis = vp.visible(bounds);
            for f in graph.frames.iter().filter(|f| f.bounds.intersects(&vis)) {
                paint::frame(window, cx, f, &vp, bounds);
            }
            counts.wires = state.wires.len();
            counts.paths = paint_wires(window, &graph, &state.wires, self.hovered_wire, &vp, bounds, lod);
            let mut cards = self.cards.iter_mut().peekable();
            for &ix in &state.nodes {
                match lod {
                    Lod::Silhouette => paint::silhouette(window, &graph.nodes[ix as usize], &vp, bounds),
                    Lod::Compact => paint::compact(window, cx, &graph, ix, &vp, bounds),
                    Lod::Full => {
                        while cards.peek().is_some_and(|(c, _)| *c < ix) {
                            cards.next();
                        }
                        if let Some((_, card)) = cards.next_if(|(c, _)| *c == ix) {
                            card.paint(window, cx);
                            counts.cards += 1;
                        } else {
                            paint::compact(window, cx, &graph, ix, &vp, bounds);
                        }
                    }
                }
                if lod != Lod::Silhouette {
                    paint::sockets(window, &graph, ix, &vp, bounds, self.hovered_socket);
                }
            }
            counts.nodes = state.nodes.len();
            let mut stats = self.shared.stats.borrow_mut();
            stats.counts = counts;
            stats.zoom = vp.zoom;
            stats.lod = Some(lod);
            if self.overlay {
                stats.paint(window, cx, bounds);
            }
        });
        *self.shared.drawn_wires.borrow_mut() = std::mem::take(&mut state.wires);
        self.listen(window, bounds, &state.hitbox);
        let mut stats = self.shared.stats.borrow_mut();
        stats.record(state.started);
        if self.frame_log {
            stats.maybe_log();
        }
        if self.animate {
            window.request_animation_frame();
        }
    }
}

fn paint_wires(window: &mut Window, graph: &CanvasGraph, visible: &[u32], hovered: Option<u32>, vp: &Viewport, canvas: Bounds<Pixels>, lod: Lod) -> usize {
    let straight = lod == Lod::Silhouette;
    let mut batch = WireBatch::new(vp.zoom, straight);
    let mut routed = Vec::new();
    for &i in visible {
        let w = &graph.wires[i as usize];
        batch.add(w.role, &wires::points(graph, w), vp, canvas);
        routed.extend(w.route.iter().copied());
    }
    let mut paths = batch.paint(window);
    if let Some(w) = hovered.and_then(|i| graph.wires.get(i as usize)) {
        wires::paint_single(window, w.role, &wires::points(graph, w), vp, canvas, straight);
        paths += 1;
    }
    if lod != Lod::Silhouette {
        for r in routed {
            paint::reroute(window, &graph.reroutes[r as usize], vp, canvas);
        }
    }
    paths
}

impl CanvasElement {
    /// Pointer input: wheel zoom and pan anywhere over the canvas (cards let the wheel through),
    /// drags and hover through the view; move and up are window-level so a drag never loses them.
    fn listen(&self, window: &mut Window, bounds: Bounds<Pixels>, hitbox: &Hitbox) {
        let (view, hb) = (self.view.clone(), hitbox.clone());
        window.on_mouse_event(move |e: &ScrollEvent, phase, window, cx| {
            if phase == DispatchPhase::Bubble && hb.should_handle_scroll(window) {
                view.update(cx, |v, cx| v.on_scroll(e, bounds, window, cx));
            }
        });
        let (view, hb) = (self.view.clone(), hitbox.clone());
        window.on_mouse_event(move |e: &MouseDownEvent, phase, window, cx| {
            if phase == DispatchPhase::Bubble && hb.is_hovered(window) {
                view.update(cx, |v, cx| v.on_down(e, bounds, window, cx));
            }
        });
        let (view, hb) = (self.view.clone(), hitbox.clone());
        window.on_mouse_event(move |e: &MouseMoveEvent, phase, window, cx| {
            if phase == DispatchPhase::Bubble {
                let over = hb.is_hovered(window);
                view.update(cx, |v, cx| v.on_move(e, bounds, over, window, cx));
            }
        });
        let view = self.view.clone();
        window.on_mouse_event(move |e: &MouseUpEvent, phase, _, cx| {
            if phase == DispatchPhase::Bubble {
                view.update(cx, |v, cx| v.on_up(e, cx));
            }
        });
    }
}

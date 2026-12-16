//! `CanvasElement`: one GPUI element that paints the whole canvas: grid, frames, wires batched
//! per colour, reroutes, nodes at their level of detail (full-detail cards laid out through the
//! rem-zoom wrapper) and sockets. Culling goes through the grid indices; input goes to the canvas
//! view.

use gpui_kit::*;
use graft_tokens::activity::ActivityPhase;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;
#[cfg(feature = "dev")]
use std::time::Instant;

use super::activity::Activity;
use super::activity_paint as activity_paint;
use super::borders;
use super::compact;
use super::decor::{self, Decor};
use super::geometry;
use super::index::GridIndex;
use super::minimap::{self, MinimapCache};
use super::model::{CanvasGraph, Socket};
use super::paint;
use super::rem_zoom::RemZoom;
use super::view::CanvasView;
use super::viewport::{Lod, Viewport};
use super::wires::{self, Shape, WireBatch, WireStyle};

/// Shared between the view and its element across frames.
#[derive(Clone)]
pub struct Shared {
    pub graph: Rc<RefCell<CanvasGraph>>,
    pub nodes: Rc<GridIndex>,
    pub wires: Rc<GridIndex>,
    pub wire_bounds: Rc<Vec<Bounds<f32>>>,
    #[cfg(feature = "dev")]
    pub stats: Rc<RefCell<super::overlay::FrameStats>>,
    /// The canvas bounds of the last prepaint (window coordinates).
    pub bounds: Rc<Cell<Option<Bounds<Pixels>>>>,
    /// How far the view's centre must move (graph units) to keep the content where it was on screen after
    /// the canvas changed size (the dock collapsed or opened); the view takes it at its next render.
    pub resize_shift: Rc<Cell<Point<f32>>>,
    /// Wires drawn last frame (hover hit-testing looks only at these).
    pub drawn_wires: Rc<RefCell<Vec<u32>>>,
    /// Bumped whenever the view-model's geometry changes (projection, drag step): the minimap
    /// rebuilds its blocks only then.
    pub generation: Rc<Cell<u64>>,
    pub minimap: Rc<RefCell<Option<MinimapCache>>>,
    /// A redraw is already scheduled (animations redraw at `activity::REDRAW_INTERVAL`, not every vsync).
    pub tick: Rc<Cell<bool>>,
}

pub struct CanvasElement {
    pub view: Entity<CanvasView>,
    pub shared: Shared,
    pub viewport: Viewport,
    pub cards: Vec<(u32, RemZoom)>,
    /// Media slots of painted (compact) nodes, laid out at the slot's rectangle.
    pub media_cards: Vec<(u32, RemZoom)>,
    pub hovered_wire: Option<u32>,
    pub hovered_node: Option<u32>,
    pub hovered_socket: Option<Socket>,
    pub hovered_row: Option<Socket>,
    pub decor: Decor,
    pub wire_style: WireStyle,
    /// The minimap's place, when it shows.
    pub minimap: Option<Bounds<Pixels>>,
    /// Whether the dotted grid shows.
    pub grid: bool,
    #[cfg(feature = "dev")]
    pub harness: super::harness::Harness,
    /// What the run looks like on each node, and the preview images to release from the GPU atlas.
    pub activity: Rc<Activity>,
    /// Nodes an agent just edited, by index, with how visible the mark still is (1 fresh, 0 gone).
    pub agent: std::collections::HashMap<u32, f32>,
    pub retired: Vec<Arc<RenderImage>>,
    /// When the view began building this frame (cards included): the overlay's "canvas" time.
    #[cfg(feature = "dev")]
    pub started: Instant,
    /// The resize cursor over a resize handle (`false`), or for the whole window while a resize
    /// drag is under way (`true`).
    pub cursor: Option<(CursorStyle, bool)>,
    /// The socket a refused Run points at and how far its pulse has gone (0 to 1).
    pub socket_pulse: Option<(Socket, f32)>,
    /// The node and the frame whose title an open rename field stands in for: not painted.
    pub renaming: (Option<u32>, Option<u32>),
}

pub struct Prepaint {
    hitbox: Hitbox,
    pub(super) nodes: Vec<u32>,
    pub(super) wires: Vec<u32>,
}

impl Element for CanvasElement {
    type RequestLayoutState = ();
    type PrepaintState = Prepaint;

    fn id(&self) -> Option<ElementId> {
        Some("graft-canvas".into())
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
        if let Some(old) = self.shared.bounds.get().filter(|old| *old != bounds) {
            // The content keeps its place on screen: the view's centre follows the canvas's top-left corner.
            let z = self.viewport.zoom;
            let shift = point(f32::from(bounds.size.width - old.size.width) / (2.0 * z), f32::from(bounds.size.height - old.size.height) / (2.0 * z));
            let total = self.shared.resize_shift.get();
            self.shared.resize_shift.set(point(total.x + shift.x, total.y + shift.y));
            self.viewport.center = point(self.viewport.center.x + shift.x, self.viewport.center.y + shift.y);
        }
        if self.shared.bounds.get() != Some(bounds) {
            // The view chose its cards (and placed the Run widget) for other bounds: draw this frame,
            // rebuild for the next. A notify while drawing schedules no frame, so it waits for one.
            self.shared.bounds.set(Some(bounds));
            cx.notify(self.view.entity_id());
            let view = self.view.entity_id();
            window.on_next_frame(move |_, cx| cx.notify(view));
        }
        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);
        let vp = self.viewport;
        let vis = vp.visible(bounds);
        let graph = self.shared.graph.borrow();
        let mut nodes: Vec<u32> =
            self.shared.nodes.query(vis).into_iter().filter(|i| geometry::node_bounds(&graph.nodes[*i as usize]).intersects(&vis)).collect();
        // Paint order: newest last (the projection's order), the selection above everything.
        nodes.sort_by_key(|i| self.decor.selection.nodes.contains(i));
        let wire_bounds = &self.shared.wire_bounds;
        // The wire picked up from its input is not drawn (nor hit-tested) while it is dragged.
        let hidden = self.decor.hidden_wire;
        let wires: Vec<u32> = self.shared.wires.query(vis).into_iter().filter(|i| Some(*i) != hidden && wire_bounds[*i as usize].intersects(&vis)).collect();
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            for (ix, card) in &mut self.cards {
                let r = vp.rect_to_screen(geometry::node_bounds(&graph.nodes[*ix as usize]), bounds);
                card.prepaint(r, window, cx);
            }
            for (ix, card) in &mut self.media_cards {
                if let Some(rect) = geometry::media_rect(&graph.nodes[*ix as usize]) {
                    card.prepaint(vp.rect_to_screen(rect, bounds), window, cx);
                }
            }
        });
        Prepaint { hitbox, nodes, wires }
    }

    fn paint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), state: &mut Prepaint, window: &mut Window, cx: &mut App) {
        let vp = self.viewport;
        let lod = Lod::for_zoom(vp.zoom);
        let shape = Shape::new(self.wire_style, vp.zoom);
        // Far out the silhouettes would hide most of every wire: simplified wires go over them.
        let far = lod == Lod::Silhouette;
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        for image in self.retired.drain(..) {
            if window.drop_image(image).is_ok() {
                super::runinfo::count_dropped();
            }
        }
        let pulse = activity_paint::pulse();
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            paint::grid(window, bounds, &vp, self.grid);
            let vis = vp.visible(bounds);
            for (i, f) in graph.frames.iter().enumerate().filter(|(_, f)| f.bounds.intersects(&vis)) {
                paint::frame(window, cx, f, self.renaming.1 != Some(i as u32), &vp, bounds);
            }
            decor::frame_selected(window, &graph, &self.decor, &vp, bounds);
            let shown = &state.wires;
            // Each painted node finds its card (and media card) in one lookup, not a scan of every card.
            let cards: HashMap<u32, usize> = self.cards.iter().enumerate().map(|(i, (ix, _))| (*ix, i)).collect();
            let media_cards: HashMap<u32, usize> = self.media_cards.iter().enumerate().map(|(i, (ix, _))| (*ix, i)).collect();
            if !far {
                paint_wires(window, &graph, shown, self.hovered_wire, &vp, bounds, shape);
                wires::paint_named(window, &graph, self.hovered_node, &vp, bounds, shape);
                decor::wires(window, &graph, &self.decor, &vp, bounds, shape);
                decor::reroutes_selected(window, &graph, &self.decor, &vp, bounds);
            }
            for &ix in &state.nodes {
                if lod != Lod::Silhouette {
                    paint::shadow(window, &graph.nodes[ix as usize], self.decor.selection.nodes.contains(&ix), &vp, bounds);
                    if self.activity.active == Some(ix) {
                        activity_paint::glow(window, &graph.nodes[ix as usize], &vp, bounds, pulse);
                    }
                    if let Some(s) = self.agent.get(&ix) {
                        activity_paint::agent_glow(window, &graph.nodes[ix as usize], *s, &vp, bounds);
                    }
                }
                // Full LOD has a card for every visible node; compact LOD only for live nodes
                // (pointer, focus, slider drag, open option list); the rest are painted.
                let card = cards.get(&ix).map(|&i| &mut self.cards[i]);
                match (lod, card) {
                    (Lod::Silhouette, _) => paint::silhouette(window, &graph.nodes[ix as usize], &vp, bounds),
                    (_, Some((_, card))) => {
                        card.paint(window, cx);
                    }
                    (_, None) => {
                        compact::compact(window, cx, &graph, ix, self.renaming.0 != Some(ix), &vp, bounds);
                        if let Some(s) = self.hovered_row.filter(|s| s.node == ix) {
                            compact::row_buttons(window, cx, &graph, s, &vp, bounds);
                        }
                        if let Some((_, media)) = media_cards.get(&ix).map(|&i| &mut self.media_cards[i]) {
                            let clip = vp.rect_to_screen(geometry::node_bounds(&graph.nodes[ix as usize]), bounds);
                            window.with_content_mask(Some(ContentMask { bounds: clip }), |window| media.paint(window, cx));
                        }
                    }
                }
                if lod != Lod::Silhouette {
                    paint::lock_glyph(window, cx, &graph.nodes[ix as usize], &vp, bounds);                }
                decor::dim(window, &graph.nodes[ix as usize], &vp, bounds);
                if lod != Lod::Silhouette {
                    decor::lit_row(window, &graph, ix, &self.decor, &vp, bounds);
                }
                if let Some(v) = self.activity.nodes.get(&ix) {
                    if lod != Lod::Silhouette {
                        activity_paint::preview(window, v, &graph.nodes[ix as usize], &vp, bounds);
                    }
                    activity_paint::mark(window, cx, &graph.nodes[ix as usize], v, &vp, bounds);
                }
                // The one border, over everything that filled the card.
                let marks = borders::Marks {
                    hovered: self.hovered_node == Some(ix),
                    selected: self.decor.selection.nodes.contains(&ix),
                    phase: self.activity.nodes.get(&ix).map(|v| v.phase).or(graph.nodes[ix as usize].failed().then_some(ActivityPhase::Failed)),
                    agent: self.agent.get(&ix).copied(),
                };
                borders::paint(window, &graph.nodes[ix as usize], marks, &vp, bounds);
                if lod != Lod::Silhouette {
                    let emphasis = self.decor.snap.or(self.hovered_socket);
                    paint::sockets(window, &graph, ix, &vp, bounds, emphasis, &self.decor.dim, self.socket_pulse);
                }
            }
            if far {
                paint_wires(window, &graph, shown, self.hovered_wire, &vp, bounds, shape);
                decor::wires(window, &graph, &self.decor, &vp, bounds, shape);
            }
            // Phase tags go over every node, so a tag is never hidden by its neighbour.
            for &ix in &state.nodes {
                if let Some(v) = self.activity.nodes.get(&ix) {
                    activity_paint::tag_above(window, cx, &graph.nodes[ix as usize], v, &vp, bounds);
                }
            }
            decor::temp_wire(window, &self.decor, &vp, bounds, shape);
            decor::marquee(window, &self.decor, &vp, bounds);
            if let Some(r) = self.minimap {
                minimap::paint(window, &self.shared, &vp, bounds, r);
            }
        });
        #[cfg(feature = "dev")]
        self.harness_frame(&graph, state, lod, bounds, window, cx);
        *self.shared.drawn_wires.borrow_mut() = std::mem::take(&mut state.wires);
        match self.cursor {
            Some((style, true)) => window.set_window_cursor_style(style),
            Some((style, false)) => window.set_cursor_style(style, &state.hitbox),
            None => {}
        }
        self.listen(window, bounds, &state.hitbox);
        if self.socket_pulse.is_some() {
            window.request_animation_frame();
        } else if self.activity.running() || !self.agent.is_empty() {
            self.schedule_redraw(window, cx);
        }
    }
}

impl CanvasElement {
    /// The glow pulse and the agent fade redraw at the pulse rate instead of every vsync: one timer
    /// at a time, whatever number of paints ask.
    fn schedule_redraw(&self, window: &mut Window, cx: &mut App) {
        if self.shared.tick.replace(true) {
            return;
        }
        let tick = self.shared.tick.clone();
        window
            .spawn(cx, async move |cx| {
                cx.background_executor().timer(graft_tokens::activity::REDRAW_INTERVAL).await;
                tick.set(false);
                cx.update(|window, _| window.refresh()).ok();
            })
            .detach();
    }
}

fn paint_wires(window: &mut Window, graph: &CanvasGraph, visible: &[u32], hovered: Option<u32>, vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) -> usize {
    let mut batch = WireBatch::new(vp.zoom, shape);
    let mut routed = Vec::new();
    for &i in visible {
        let w = &graph.wires[i as usize];
        batch.add(w.role, &wires::points(graph, w), vp, canvas);
        routed.extend(w.route.iter().copied());
    }
    let mut paths = batch.paint(window);
    if let Some(w) = hovered.and_then(|i| graph.wires.get(i as usize)) {
        wires::paint_single(window, w.role, &wires::points(graph, w), vp, canvas, shape);
        paths += 1;
    }
    if !shape.simple {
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
        window.on_mouse_event(move |e: &MouseUpEvent, phase, window, cx| {
            if phase == DispatchPhase::Bubble {
                view.update(cx, |v, cx| v.on_up(e, bounds, window, cx));
            }
        });
    }
}

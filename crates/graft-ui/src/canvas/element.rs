//! The elements behind two of the canvas's layers (`layers`): `BackElement` paints the grid, frames, wires
//! batched per colour and reroutes, `CanvasElement` the nodes at their level of detail (full-detail cards laid
//! out through the rem-zoom wrapper) and sockets. Culling goes through the grid indices; input goes to the
//! canvas view.

use gpui_kit::*;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use super::activity_paint;
use super::borders;
use super::compact;
use super::decor::{self, Decor};
use super::geometry;
use super::index::GridIndex;
use super::layers::Scene;
use super::minimap::MinimapCache;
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
    /// Wires drawn last frame (hover hit-testing looks only at these).
    pub drawn_wires: Rc<RefCell<Vec<u32>>>,
    /// Bumped whenever the view-model's geometry changes (projection, drag step): the minimap
    /// rebuilds its blocks only then.
    pub generation: Rc<Cell<u64>>,
    pub minimap: Rc<RefCell<Option<MinimapCache>>>,
    pub painted: Rc<RefCell<Painted>>,
}

/// The nodes the card layer painted last, in order, for what is painted over them.
#[derive(Default)]
pub struct Painted {
    pub nodes: Vec<u32>,
    /// Those `motion` paints the rest of: what a running node shows of its run, its border and its sockets. So a step
    /// or a preview draws this one card's marks again and not every card. A card with another one on top is not
    /// among them, for `motion` paints over every card.
    pub moving: HashSet<u32>,
}

/// The grid, frames, wires and reroutes, under everything else.
pub struct BackElement {
    pub view: Entity<CanvasView>,
    pub shared: Shared,
    pub viewport: Viewport,
    pub hovered_wire: Option<u32>,
    pub hovered_node: Option<u32>,
    pub decor: Rc<Decor>,
    pub wire_style: WireStyle,
    /// Whether the dotted grid shows.
    pub grid: bool,
    /// Wires with data on the move: `motion` draws them.
    pub lifted: Rc<Vec<u32>>,
    /// The frame whose title an open rename field stands in for: not painted.
    pub renaming: Option<u32>,
}

fn fill_parent(window: &mut Window, cx: &mut App) -> LayoutId {
    let mut style = Style::default();
    style.size.width = relative(1.).into();
    style.size.height = relative(1.).into();
    window.request_layout(style, [], cx)
}

/// The wires in view, without the one picked up from its input.
fn wires_in_view(shared: &Shared, vis: Bounds<f32>, hidden: Option<u32>) -> Vec<u32> {
    shared.wires.query(vis).into_iter().filter(|i| Some(*i) != hidden && shared.wire_bounds[*i as usize].intersects(&vis)).collect()
}

impl Element for BackElement {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, window: &mut Window, cx: &mut App) -> (LayoutId, ()) {
        (fill_parent(window, cx), ())
    }

    fn prepaint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), window: &mut Window, cx: &mut App) {
        let old = self.shared.bounds.replace(Some(bounds));
        if old == Some(bounds) {
            return;
        }
        // The content keeps its place on screen: the view's centre follows the canvas's top-left corner. The
        // layers over this one are drawn for the new size in this frame already.
        let z = 2.0 * self.viewport.zoom;
        let shift = old.map_or(point(0.0, 0.0), |old| point(f32::from(bounds.size.width - old.size.width) / z, f32::from(bounds.size.height - old.size.height) / z));
        self.viewport = self.view.update(cx, |v, _| {
            v.follow_resize(shift, bounds);
            v.viewport
        });
        // What was worked out for the old size is worked out again. A notify while drawing schedules no frame,
        // so it waits for one.
        let view = self.view.entity_id();
        window.on_next_frame(move |_, cx| cx.notify(view));
    }

    fn paint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), _: &mut (), window: &mut Window, cx: &mut App) {
        let vp = self.viewport;
        let shape = Shape::new(self.wire_style, vp.zoom);
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            paint::grid(window, bounds, &vp, self.grid);
            let vis = vp.visible(bounds);
            for (i, f) in graph.frames.iter().enumerate().filter(|(_, f)| f.bounds.intersects(&vis)) {
                paint::frame(window, cx, f, self.renaming != Some(i as u32), &vp, bounds);
            }
            decor::frame_selected(window, &graph, &self.decor, &vp, bounds);
            // Far out the card layer paints the wires, over the silhouettes.
            if shape.simple {
                return;
            }
            let shown = wires_in_view(&self.shared, vis, self.decor.hidden_wire);
            let still: Vec<u32> = shown.iter().copied().filter(|w| self.lifted.binary_search(w).is_err()).collect();
            paint_wires(window, &graph, &still, self.hovered_wire, &vp, bounds, shape);
            wires::paint_named(window, &graph, self.hovered_node, &vp, bounds, shape);
            decor::wires(window, &graph, &self.decor, &vp, bounds, shape);
            decor::reroutes_selected(window, &graph, &self.decor, &vp, bounds);
            *self.shared.drawn_wires.borrow_mut() = shown;
        });
    }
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
    pub scene: Scene,
    pub wire_style: WireStyle,
    /// Nodes an agent just edited, by index, with how visible the mark still is (1 fresh, 0 gone).
    pub agent: HashMap<u32, f32>,
    /// The nodes whose shadow and glow `motion` paints.
    pub glowing: Rc<HashSet<u32>>,
    /// The resize cursor over a resize handle (`false`), or for the whole window while a resize
    /// drag is under way (`true`).
    pub cursor: Option<(CursorStyle, bool)>,
    /// The node whose title an open rename field stands in for: not painted.
    pub renaming: Option<u32>,
}

pub struct Prepaint {
    hitbox: Hitbox,
    nodes: Vec<u32>,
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
        (fill_parent(window, cx), ())
    }

    fn prepaint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), window: &mut Window, cx: &mut App) -> Prepaint {
        let hitbox = window.insert_hitbox(bounds, HitboxBehavior::Normal);
        let vp = self.viewport;
        let vis = vp.visible(bounds);
        let graph = self.shared.graph.borrow();
        let mut nodes: Vec<u32> =
            self.shared.nodes.query(vis).into_iter().filter(|i| geometry::node_bounds(&graph.nodes[*i as usize]).intersects(&vis)).collect();
        // Paint order: newest last (the projection's order), the selection above everything.
        nodes.sort_by_key(|i| self.scene.decor.selection.nodes.contains(i));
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
        Prepaint { hitbox, nodes }
    }

    fn paint(&mut self, _: Option<&GlobalElementId>, _: Option<&InspectorElementId>, bounds: Bounds<Pixels>, _: &mut (), state: &mut Prepaint, window: &mut Window, cx: &mut App) {
        let vp = self.viewport;
        let lod = Lod::for_zoom(vp.zoom);
        let shape = Shape::new(self.wire_style, vp.zoom);
        let graph = self.shared.graph.clone();
        let graph = graph.borrow();
        let (decor, activity) = (&self.scene.decor, &self.scene.activity);
        let moving: HashSet<u32> = if lod == Lod::Silhouette {
            HashSet::new()
        } else {
            state.nodes.iter().copied().filter(|ix| self.glowing.contains(ix) && !lies_under(&graph, &state.nodes, *ix)).collect()
        };
        window.with_content_mask(Some(ContentMask { bounds }), |window| {
            // Each painted node finds its card (and media card) in one lookup, not a scan of every card.
            let cards: HashMap<u32, usize> = self.cards.iter().enumerate().map(|(i, (ix, _))| (*ix, i)).collect();
            let media_cards: HashMap<u32, usize> = self.media_cards.iter().enumerate().map(|(i, (ix, _))| (*ix, i)).collect();
            for &ix in &state.nodes {
                if lod != Lod::Silhouette && !self.glowing.contains(&ix) {
                    paint::shadow(window, &graph.nodes[ix as usize], decor.selection.nodes.contains(&ix), &vp, bounds);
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
                        compact::compact(window, cx, &graph, ix, self.renaming != Some(ix), &vp, bounds);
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
                    paint::lock_glyph(window, cx, &graph.nodes[ix as usize], &vp, bounds);
                }
                decor::dim(window, &graph.nodes[ix as usize], &vp, bounds);
                if lod != Lod::Silhouette {
                    decor::lit_row(window, &graph, ix, decor, &vp, bounds);
                }
                let apart = moving.contains(&ix);
                if let Some(v) = activity.nodes.get(&ix).filter(|_| !(apart && activity.is_running(ix))) {
                    if lod != Lod::Silhouette {
                        activity_paint::preview(window, v, &graph.nodes[ix as usize], &vp, bounds);
                    }
                    activity_paint::mark(window, cx, &graph.nodes[ix as usize], v, false, &vp, bounds);
                }
                if apart {
                    continue;
                }
                // The one border, over everything that filled the card.
                let marks = borders::Marks::of(&graph.nodes[ix as usize], ix, &self.scene, self.hovered_node, self.agent.get(&ix).copied());
                borders::paint(window, &graph.nodes[ix as usize], marks, &vp, bounds);
                if lod != Lod::Silhouette {
                    paint::sockets(window, &graph, ix, &vp, bounds, decor.snap.or(self.hovered_socket), &decor.dim, &self.scene.lit);
                }
            }
            // Far out the silhouettes would hide most of every wire: simplified wires go over them.
            if shape.simple {
                let shown = wires_in_view(&self.shared, vp.visible(bounds), decor.hidden_wire);
                paint_wires(window, &graph, &shown, self.hovered_wire, &vp, bounds, shape);
                decor::wires(window, &graph, decor, &vp, bounds, shape);
                *self.shared.drawn_wires.borrow_mut() = shown;
            }
            // Names go over the wires too: far out they are all that tells one block from another.
            if lod == Lod::Silhouette {
                for &ix in &state.nodes {
                    paint::silhouette_title(window, cx, &graph.nodes[ix as usize], &vp, bounds);
                }
            }
            // Phase tags go over every node, so a tag is never hidden by its neighbour.
            for &ix in &state.nodes {
                if let Some(v) = activity.nodes.get(&ix) {
                    activity_paint::tag_above(window, cx, &graph.nodes[ix as usize], v, &vp, bounds);
                }
            }
            decor::temp_wire(window, decor, &vp, bounds, shape);
            decor::marquee(window, decor, &vp, bounds);
        });
        *self.shared.painted.borrow_mut() = Painted { nodes: std::mem::take(&mut state.nodes), moving };
        match self.cursor {
            Some((style, true)) => window.set_window_cursor_style(style),
            Some((style, false)) => window.set_cursor_style(style, &state.hitbox),
            None => {}
        }
        self.listen(window, bounds, &state.hitbox);
    }
}

/// Whether a card painted after `ix` lies over a part of it.
fn lies_under(graph: &CanvasGraph, painted: &[u32], ix: u32) -> bool {
    let area = geometry::node_bounds(&graph.nodes[ix as usize]);
    painted.iter().skip_while(|n| **n != ix).skip(1).any(|n| geometry::node_bounds(&graph.nodes[*n as usize]).intersects(&area))
}

fn paint_wires(window: &mut Window, graph: &CanvasGraph, visible: &[u32], hovered: Option<u32>, vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
    let mut batch = WireBatch::new(vp.zoom, shape);
    let mut routed = Vec::new();
    for &i in visible {
        let w = &graph.wires[i as usize];
        batch.add(w.role, &wires::points(graph, w), vp, canvas);
        routed.extend(w.route.iter().copied());
    }
    batch.paint(window);
    if let Some(w) = hovered.and_then(|i| graph.wires.get(i as usize)) {
        wires::paint_single(window, w.role, &wires::points(graph, w), vp, canvas, shape);
    }
    if !shape.simple {
        for r in routed {
            paint::reroute(window, &graph.reroutes[r as usize], vp, canvas);
        }
    }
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

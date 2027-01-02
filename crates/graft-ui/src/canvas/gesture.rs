//! The canvas's one gesture state machine. A left press records what it hit (`hit` priority) as a
//! pending click; past the drag threshold it becomes a move (nodes, reroutes, frames with what they
//! contain), a frame resize, a wire drag (from an output, from an empty input, or picking up the
//! wire of a connected input) or a marquee. Middle drags pan anywhere; a rem slider drag is its own
//! state (its value moves only the view-model until release). Move and up are window-level (the
//! element listens on the window), so a drag never loses its pointer; Escape cancels any gesture,
//! slider drags included, and the document, never touched mid-drag, is projected again. What a
//! finished gesture commits is in `finish`.

use gpui_kit::*;
use graft_graph::SelectOp;
use graft_tokens::{self as tk, Size};
use std::cell::RefCell;
use std::collections::HashMap;

use super::controls::Key;
use super::geometry;
use super::hit::{Hit, Hover, sockets_of};
use super::model::{Side, Socket, Value};
use super::project::is_fixed;
use super::view::CanvasView;

#[derive(Clone, Copy, Debug)]
pub struct Pending {
    pub at: Point<Pixels>,
    pub hit: Hit,
    /// Shift or Ctrl: toggle on click, add on marquee.
    pub extend: bool,
}

pub struct MoveDrag {
    pub nodes: Vec<(u32, Point<f32>)>,
    pub reroutes: Vec<(u32, Point<f32>)>,
    pub frames: Vec<(u32, Bounds<f32>)>,
    pub start: Point<f32>,
    pub delta: Point<f32>,
    /// A lone, unconnected node held over a wire it fits on: release inserts it there.
    pub insert: Option<u32>,
    /// Whether the node fits on a wire, per wire asked so far during this drag.
    pub fits: RefCell<HashMap<u32, bool>>,
}

/// What a resize drag sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResizeTarget {
    Frame(u32),
    /// A node: its width, and its height too when `height` (a corner drag on a node that resizes in
    /// height).
    Node { ix: u32, height: bool },
}

pub struct ResizeDrag {
    pub target: ResizeTarget,
    pub origin: Bounds<f32>,
    pub start: Point<f32>,
    pub delta: Point<f32>,
}

pub struct WireDrag {
    /// The socket the wire hangs from (the source output when a wire was picked up).
    pub fixed: Socket,
    pub cursor: Point<f32>,
    pub snap: Option<Socket>,
    /// The wire picked up from its input (hidden while dragged).
    pub picked: Option<u32>,
    /// `can_connect` ranks asked so far during this drag.
    pub ranks: RefCell<HashMap<Socket, u8>>,
}

pub enum Gesture {
    Idle,
    Pending(Pending),
    /// A drag with the middle button, or with the left one while Space is held.
    Pan { last: Point<Pixels>, button: MouseButton },
    Marquee { from: Point<f32>, to: Point<f32>, additive: bool },
    Move(MoveDrag),
    Resize(ResizeDrag),
    Wire(WireDrag),
    /// `start`: the row's value when the press began (the document's), restored by Escape.
    Slider { key: Key, start: Value },
    /// A curve point being dragged on its node.
    Curve(super::curve_edit::CurveDrag),
}

impl Gesture {
    pub fn name(&self) -> &'static str {
        match self {
            Gesture::Idle => "idle",
            Gesture::Pending(_) => "click",
            Gesture::Pan { .. } => "pan",
            Gesture::Marquee { .. } => "marquee",
            Gesture::Move(_) => "move",
            Gesture::Resize(_) => "resize",
            Gesture::Wire(_) => "wire",
            Gesture::Slider { .. } => "slider",
            Gesture::Curve(_) => "curve",
        }
    }
}

impl CanvasView {
    pub(super) fn on_down(&mut self, e: &MouseDownEvent, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        self.pointer = e.position;
        self.shut_card();
        match e.button {
            // A middle-button pan leaves focus where it is, so a card field keeps its focus (and
            // its widget entity) while the view moves away.
            MouseButton::Middle => {
                self.gesture = Gesture::Pan { last: e.position, button: MouseButton::Middle };
                window.prevent_default();
            }
            // The menu takes focus; preventing the default stops the canvas taking it back.
            MouseButton::Right => {
                self.open_context(e.position, canvas, window, cx);
                window.prevent_default();
            }
            MouseButton::Left => {
                let hit = self.hit_at(e.position, canvas);
                if let Hit::Widget((ix, _)) = hit {
                    // A painted card has no buttons of its own: a press on a drawn one acts at once.
                    if self.painted(ix)
                        && let Some(act) = self.row_act_at(ix, e.position, canvas)
                    {
                        window.prevent_default();
                        return self.row_act(act, window, cx);
                    }
                    self.arm_compact(ix, e, cx);
                    return;
                }
                window.focus(&self.focus, cx);
                if e.click_count >= 2 && self.double_click(hit, e.position, canvas, window, cx) {
                    // The palette's field keeps the focus the press would hand back to the canvas.
                    window.prevent_default();
                    return;
                }
                let extend = e.modifiers.shift || e.modifiers.control;
                self.gesture = Gesture::Pending(Pending { at: e.position, hit, extend });
            }
            _ => {}
        }
    }

    pub(super) fn on_move(&mut self, e: &MouseMoveEvent, canvas: Bounds<Pixels>, over: bool, window: &mut Window, cx: &mut Context<Self>) {
        self.pointer = e.position;
        self.snap_bypass = e.modifiers.alt;
        match &mut self.gesture {
            Gesture::Idle => {
                let hover = if over { self.hover_at(e.position, canvas) } else { Default::default() };
                if self.keeps_card(&self.hover, &hover, e.position, over) {
                    return;
                }
                if hover != self.hover {
                    self.hover = hover;
                    self.reopen_card();
                    self.disarm_compact(window, cx);
                    cx.notify();
                }
            }
            Gesture::Pending(p) => {
                let d = e.position - p.at;
                if f32::from(d.x).hypot(f32::from(d.y)) >= tk::size(Size::DragThreshold) {
                    let p = *p;
                    self.begin_drag(p, canvas, cx);
                    self.drag_to(e.position, canvas, cx);
                    self.follow_edge(cx);
                }
            }
            Gesture::Pan { last, .. } => {
                let delta = e.position - *last;
                *last = e.position;
                self.pan(delta);
                cx.notify();
            }
            Gesture::Slider { key, .. } => {
                let key = *key;
                self.slide(key, e.position, window, cx);
            }
            Gesture::Curve(drag) => {
                let drag = drag.clone();
                self.drag_curve(&drag, e.position, cx);
            }
            _ => {
                self.drag_to(e.position, canvas, cx);
                self.follow_edge(cx);
            }
        }
    }

    /// Whether the hover card of what the pointer rested on stays, with the pointer at `at` and `now` under it: a card with
    /// buttons waits for a pointer on its way to them, over nothing else.
    pub(super) fn keeps_card(&self, was: &Hover, now: &Hover, at: Point<Pixels>, over: bool) -> bool {
        let near = self.card_buttons.get() && self.card_rect.get().is_some_and(|r| r.dilate(px(tk::space(tk::Space::L))).contains(&at));
        was.card.or(was.info).is_some() && ((near && now.node.is_none()) || (!over && self.card_hot.get()))
    }

    pub(super) fn on_up(&mut self, e: &MouseUpEvent, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        if let Some((_, up)) = self.passed_on.as_mut().filter(|_| e.button == MouseButton::Left) {
            *up = Some(e.clone());
        }
        let ends = match self.gesture {
            Gesture::Idle => false,
            Gesture::Pan { button, .. } => e.button == button,
            _ => e.button == MouseButton::Left,
        };
        if !ends {
            return;
        }
        match std::mem::replace(&mut self.gesture, Gesture::Idle) {
            Gesture::Slider { key, start } => self.finish_slider(key, start, cx),
            Gesture::Curve(drag) => self.finish_curve(drag, cx),
            Gesture::Pan { .. } | Gesture::Idle => {}
            g => self.finish(g, e.position, canvas, window, cx),
        }
        cx.notify();
    }

    /// Escape during a gesture: drop it and show the document as it is (nothing was committed).
    pub(super) fn cancel_gesture(&mut self, cx: &mut Context<Self>) -> bool {
        let g = std::mem::replace(&mut self.gesture, Gesture::Idle);
        match g {
            Gesture::Idle => false,
            g => {
                self.log(format_args!("gesture cancelled: {}", g.name()));
                self.refresh(cx);
                true
            }
        }
    }

    fn begin_drag(&mut self, p: Pending, canvas: Bounds<Pixels>, cx: &mut Context<Self>) {
        let start = self.viewport.to_graph(p.at, canvas);
        self.gesture = match p.hit {
            Hit::Node(ix) if !self.is_fixed_node(ix) => self.start_move(start, p.extend, |v| v.node_item(ix), cx),
            Hit::Reroute(r) => self.start_move(start, p.extend, |v| v.reroute_item(r), cx),
            Hit::FrameTitle(f) => self.start_move(start, p.extend, |v| v.frame_item(f), cx),
            Hit::FrameCorner(f) if self.shared.graph.borrow().frames[f as usize].locked => {
                self.notice("The frame is locked: unlock it from its menu to resize it");
                Gesture::Idle
            }
            Hit::FrameCorner(f) => {
                let origin = self.shared.graph.borrow().frames[f as usize].bounds;
                Gesture::Resize(ResizeDrag { target: ResizeTarget::Frame(f), origin, start, delta: point(0.0, 0.0) })
            }
            Hit::NodeSize(ix, handle) => {
                let graph = self.shared.graph.borrow();
                let node = &graph.nodes[ix as usize];
                let height = handle == super::hit::Handle::Corner && super::rows::resizes_height(node);
                let origin = geometry::node_bounds(node);
                Gesture::Resize(ResizeDrag { target: ResizeTarget::Node { ix, height }, origin, start, delta: point(0.0, 0.0) })
            }
            Hit::Socket(s) => self.start_wire(s, start),
            _ => Gesture::Marquee { from: start, to: start, additive: p.extend },
        };
        self.log(format_args!("gesture {}", self.gesture.name()));
    }

    /// A move of the selection, after selecting what was pressed if it was not selected yet.
    fn start_move(&mut self, start: Point<f32>, extend: bool, item: impl Fn(&Self) -> Option<graft_graph::Item>, cx: &mut Context<Self>) -> Gesture {
        if let Some(item) = item(self).filter(|i| !self.editor.selection().items.contains(i)) {
            let op = if extend { SelectOp::Add(vec![item]) } else { SelectOp::Set(vec![item]) };
            self.select(op, cx);
        }
        let graph = self.shared.graph.borrow();
        // A locked frame stays where it is (and so does what it holds, unless selected itself).
        let frames: Vec<(u32, Bounds<f32>)> = self.sel.frames.iter().filter(|&&f| !graph.frames[f as usize].locked).map(|&f| (f, graph.frames[f as usize].bounds)).collect();
        let frames_locked = frames.len() < self.sel.frames.len();
        // A frame carries what lies inside it when the drag starts.
        let inside = |b: Bounds<f32>| frames.iter().any(|(_, f)| f.contains(&b.origin) && f.contains(&b.bottom_right()));
        let mut nodes: Vec<u32> = (0..graph.nodes.len() as u32)
            .filter(|i| !is_fixed(&graph.nodes[*i as usize].id))
            .filter(|i| self.sel.nodes.contains(i) || inside(geometry::node_bounds(&graph.nodes[*i as usize])))
            .collect();
        // Locked nodes stay pinned, whatever carries them.
        let locked: Vec<graft_types::NodeId> =
            nodes.iter().filter(|i| graph.nodes[**i as usize].locked).map(|i| graft_types::NodeId::new(graph.nodes[*i as usize].id.as_ref())).collect();
        nodes.retain(|i| !graph.nodes[*i as usize].locked);
        nodes.sort_unstable();
        let reroutes: Vec<u32> = (0..graph.reroutes.len() as u32)
            .filter(|i| self.sel.reroutes.contains(i) || inside(Bounds::new(graph.reroutes[*i as usize].pos, size(0.0, 0.0))))
            .collect();
        if !locked.is_empty() && nodes.is_empty() && reroutes.is_empty() && frames.is_empty() {
            drop(graph);
            self.refuse_locked(&locked);
            return Gesture::Idle;
        }
        if frames_locked && nodes.is_empty() && reroutes.is_empty() && frames.is_empty() {
            drop(graph);
            self.notice("The frame is locked: unlock it from its menu to move it");
            return Gesture::Idle;
        }
        Gesture::Move(MoveDrag {
            nodes: nodes.into_iter().map(|i| (i, graph.nodes[i as usize].pos)).collect(),
            reroutes: reroutes.into_iter().map(|i| (i, graph.reroutes[i as usize].pos)).collect(),
            frames,
            start,
            delta: point(0.0, 0.0),
            insert: None,
            fits: RefCell::new(HashMap::new()),
        })
    }

    fn start_wire(&mut self, s: Socket, start: Point<f32>) -> Gesture {
        let graph = self.shared.graph.borrow();
        let (fixed, picked) = match s.side {
            Side::Output => (s, None),
            Side::Input => match graph.input_link(s.node, s.index) {
                Some(w) => {
                    let from = graph.wires[w as usize].from;
                    (Socket { node: from.0, side: Side::Output, index: from.1 }, Some(w))
                }
                None => (s, None),
            },
        };
        Gesture::Wire(WireDrag { fixed, cursor: start, snap: None, picked, ranks: RefCell::new(HashMap::new()) })
    }

    pub(super) fn drag_to(&mut self, at: Point<Pixels>, canvas: Bounds<Pixels>, cx: &mut Context<Self>) {
        let p = self.viewport.to_graph(at, canvas);
        let snapping = self.snapping();
        match &mut self.gesture {
            Gesture::Marquee { to, .. } => *to = p,
            Gesture::Move(m) => {
                m.delta = point(p.x - m.start.x, p.y - m.start.y);
                if snapping && let Some(anchor) = m.frames.first().map(|f| f.1.origin).or_else(|| m.nodes.first().map(|n| n.1)).or_else(|| m.reroutes.first().map(|r| r.1)) {
                    m.delta = super::snap::snapped_delta(anchor, m.delta);
                }
                let lone = match (m.nodes.as_slice(), m.reroutes.is_empty() && m.frames.is_empty()) {
                    ([(ix, _)], true) => Some(*ix),
                    _ => None,
                };
                self.show_held();
                let insert = lone.and_then(|ix| self.insert_target(ix, p));
                if let Gesture::Move(m) = &mut self.gesture {
                    m.insert = insert;
                }
                self.reindex();
            }
            Gesture::Resize(r) => {
                r.delta = point(p.x - r.start.x, p.y - r.start.y);
                // Frames are structure: a resized frame's corner lands on the grid whether Snap is on or off.
                if snapping || matches!(r.target, ResizeTarget::Frame(_)) {
                    // The dragged corner (bottom right) lands on the grid.
                    r.delta = super::snap::snapped_delta(r.origin.bottom_right(), r.delta);
                }
                let node = matches!(r.target, ResizeTarget::Node { .. });
                self.show_held();
                if node {
                    self.reindex();
                }
            }
            Gesture::Wire(w) => {
                w.cursor = p;
                let fixed = w.fixed;
                let snap = self.find_snap(fixed, p);
                if let Gesture::Wire(w) = &mut self.gesture {
                    w.snap = snap;
                }
            }
            _ => return,
        }
        cx.notify();
    }

    /// Shows what a move or a resize has done so far: only the view-model has it until the drag ends.
    pub(super) fn show_held(&self) {
        let mut graph = self.shared.graph.borrow_mut();
        match &self.gesture {
            Gesture::Move(m) => {
                let d = m.delta;
                for (i, o) in &m.nodes {
                    graph.nodes[*i as usize].pos = point(o.x + d.x, o.y + d.y);
                }
                for (i, o) in &m.reroutes {
                    graph.reroutes[*i as usize].pos = point(o.x + d.x, o.y + d.y);
                }
                for (i, o) in &m.frames {
                    graph.frames[*i as usize].bounds.origin = point(o.origin.x + d.x, o.origin.y + d.y);
                }
            }
            Gesture::Resize(r) => match r.target {
                ResizeTarget::Frame(f) => graph.frames[f as usize].bounds = resized(r),
                ResizeTarget::Node { ix, height } => {
                    let (max_w, max_h) = room(&graph, ix, r.origin);
                    let node = &mut graph.nodes[ix as usize];
                    node.width = node_size(node, r, false).0.min(max_w);
                    if height {
                        node.height = Some(node_size(node, r, true).1.min(max_h));
                    }
                    super::rows::relayout(node);
                }
            },
            _ => {}
        }
    }

    /// Where a dragged wire snaps: over a node, the "+" row it is held on, else its best-ranked compatible
    /// socket (nearest row on a tie); elsewhere the nearest compatible socket within the snap radius.
    fn find_snap(&self, fixed: Socket, p: Point<f32>) -> Option<Socket> {
        let want = if fixed.side == Side::Output { Side::Input } else { Side::Output };
        let graph = self.shared.graph.borrow();
        let r = tk::size(Size::SnapRadius) / self.viewport.zoom;
        let near = self.shared.nodes.query(Bounds::new(point(p.x - r, p.y - r), size(2.0 * r, 2.0 * r)));
        let over = near.iter().rev().copied().find(|i| *i != fixed.node && geometry::node_bounds(&graph.nodes[*i as usize]).contains(&p));
        let candidates: Vec<(Socket, Point<f32>)> = match over {
            Some(ix) => sockets_of(&graph, ix).filter(|(s, _)| s.side == want).collect(),
            None => near.iter().flat_map(|&i| sockets_of(&graph, i)).filter(|(s, a)| s.side == want && (a.x - p.x).hypot(a.y - p.y) <= r).collect(),
        };
        let adds = over.and_then(|ix| {
            let n = &graph.nodes[ix as usize];
            let (side, i) = geometry::row_at(n, p).filter(|(side, i)| *side == want && n.port(*side, *i).is_some_and(|port| port.adds().is_some()))?;
            Some(Socket { node: ix, side, index: i as u16 })
        });
        drop(graph);
        if let Some(s) = adds.filter(|s| self.wire_rank(*s) < 3) {
            return Some(s);
        }
        candidates
            .into_iter()
            .map(|(s, a)| (self.wire_rank(s), (a.x - p.x).hypot(a.y - p.y), s))
            .filter(|(rank, _, _)| *rank < 3)
            .min_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)))
            .map(|(_, _, s)| s)
    }

    /// The nearest wire under a held, unconnected node that it fits on (an input for the wire's
    /// source and an output for its destination).
    fn insert_target(&self, ix: u32, p: Point<f32>) -> Option<u32> {
        let Gesture::Move(m) = &self.gesture else { return None };
        let near = {
            let graph = self.shared.graph.borrow();
            if graph.wires.iter().any(|w| w.from.0 == ix || w.to.0 == ix) {
                return None;
            }
            self.wires_near(&graph, p, Size::SnapRadius)
        };
        near.into_iter().find(|w| {
            let known = m.fits.borrow().get(w).copied();
            known.unwrap_or_else(|| {
                let fits = self.insert_ops(ix, *w).is_some();
                m.fits.borrow_mut().insert(*w, fits);
                fits
            })
        })
    }

    /// The `Connectable` rank (0 exact … 3 refused) of linking the dragged wire to socket `s`.
    pub(super) fn wire_rank(&self, s: Socket) -> u8 {
        let Gesture::Wire(w) = &self.gesture else { return 3 };
        if let Some(r) = w.ranks.borrow().get(&s) {
            return *r;
        }
        let rank = match self.connectable(w.fixed, s).map_or(3, |c| c.rank()) {
            // A whole asset goes into a list of references through a node in between.
            3 if s.side != w.fixed.side && s.node != w.fixed.node && self.between_wired(w.fixed, s).is_some() => 2,
            rank => rank,
        };
        w.ranks.borrow_mut().insert(s, rank);
        rank
    }

    fn is_fixed_node(&self, ix: u32) -> bool {
        is_fixed(&self.shared.graph.borrow().nodes[ix as usize].id)
    }
}

/// A resized node's width and height: the drag on its start size, clamped to its content minimum
/// (`geometry::resize_min_width`, `rows::min_height`) and whole grid cells, as every node size is.
/// The height is the start height when `height` is false.
pub fn node_size(node: &super::model::CanvasNode, r: &ResizeDrag, height: bool) -> (f32, f32) {
    let w = super::snap::snap(r.origin.size.width + r.delta.x).max(geometry::resize_min_width(node));
    let h = if height { super::snap::snap(r.origin.size.height + r.delta.y).max(super::rows::min_height(node)) } else { r.origin.size.height };
    (w, h)
}

/// How wide and tall a resize may make node `ix`: its edges stop a grid cell short of the nodes that
/// were clear to its right and below when the drag started, never smaller than the start size.
fn room(graph: &super::model::CanvasGraph, ix: u32, origin: Bounds<f32>) -> (f32, f32) {
    let gap = super::snap::cell();
    let (top, bottom, left, right) = (origin.origin.y, origin.bottom(), origin.origin.x, origin.right());
    let (mut w, mut h) = (f32::INFINITY, f32::INFINITY);
    for (_, m) in graph.nodes.iter().enumerate().filter(|(i, _)| *i as u32 != ix) {
        let b = geometry::node_bounds(m);
        if b.origin.x >= right && b.origin.y < bottom && b.bottom() > top {
            w = w.min(b.origin.x - gap - left);
        }
        if b.origin.y >= bottom && b.origin.x < right && b.right() > left {
            h = h.min(b.origin.y - gap - top);
        }
    }
    // Whole grid cells, as committed sizes are (rounding up would cross the gap).
    let fit = |v: f32| (v / gap).floor() * gap;
    (fit(w).max(origin.size.width), fit(h).max(origin.size.height))
}

/// A resized frame keeps at least a title band and a node's minimum width (whole grid cells).
pub fn resized(r: &ResizeDrag) -> Bounds<f32> {
    let min = size(super::snap::round_up(tk::size(Size::NodeMinWidth)), super::snap::round_up(geometry::title_band() * 2.0));
    let s = size((r.origin.size.width + r.delta.x).max(min.width), (r.origin.size.height + r.delta.y).max(min.height));
    Bounds::new(r.origin.origin, s)
}

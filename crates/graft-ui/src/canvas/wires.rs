//! Wires from an output socket through its reroute dots to an input socket, in one of three styles
//! (spline, angled with rounded corners, straight), built into one path per socket colour so a
//! frame issues one path per colour, not one per wire. Drawing, hit-testing, insert-on-link and
//! the spatial index all read the same pieces, so a wire is hit where it is drawn in every style
//! and level of detail. Below the compact level of detail wires are simplified (splines straight,
//! corners sharp) and faint.
//!
//! Named wires (`graft.std` Set and Get, `graft_graph::named`): compact cards titled with their name, a
//! Get's name picked from the Sets of the scope with their types, the virtual links drawn while a Set or
//! Get is hovered, Go to Set / Show Gets, and Convert to Set/Get on a link.

use gpui_kit::*;
use graft_tokens::{self as tk, Size, SocketRole};
use serde::{Deserialize, Serialize};

use super::geometry;
use super::model::{CanvasGraph, CanvasNode, Side, Socket, Value, WidgetKind, Wire};
use super::project::is_fixed;
use super::view::CanvasView;
use super::viewport::{Lod, Viewport};
use crate::editor::Editor;
use crate::theme;
pub use graft_graph::named::NamedKind;
use graft_graph::named::{self, ScopeWires};
use graft_graph::{EditOp, Input, Item, Node, NodeMap, Scope, SelectOp, Transaction};
use graft_types::{InPortRef, NodeId, OutPortRef, PortName, TypeExpr};
use std::collections::BTreeMap;
use std::rc::Rc;

/// How links are drawn (View › Wire style; kept in the canvas settings).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireStyle {
    /// Bézier curves that leave and enter sockets sideways.
    #[default]
    Spline,
    /// Horizontal and vertical runs with rounded corners.
    Angled,
    Straight,
}

impl WireStyle {
    pub const ALL: [WireStyle; 3] = [WireStyle::Spline, WireStyle::Angled, WireStyle::Straight];

    pub fn label(self) -> &'static str {
        match self {
            WireStyle::Spline => "Spline",
            WireStyle::Angled => "Angled",
            WireStyle::Straight => "Straight",
        }
    }

    #[cfg(feature = "dev")]
    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|w| w.label().eq_ignore_ascii_case(s))
    }
}

/// The shape wires take this frame: the chosen style, simplified below the compact level of detail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub style: WireStyle,
    pub simple: bool,
}

impl Shape {
    pub fn new(style: WireStyle, zoom: f32) -> Self {
        Self {
            style,
            simple: Lod::for_zoom(zoom) == Lod::Silhouette,
        }
    }
}

/// Control-point distance of a cubic quarter circle, as a share of its radius.
const KAPPA: f32 = 0.552_284_8;

/// One cubic piece of a wire; a straight piece has `line` set (its controls sit on its ends).
#[derive(Clone, Copy, Debug)]
struct Piece {
    a: Point<f32>,
    c1: Point<f32>,
    c2: Point<f32>,
    b: Point<f32>,
    line: bool,
}

fn line(a: Point<f32>, b: Point<f32>) -> Piece {
    Piece {
        a,
        c1: a,
        c2: b,
        b,
        line: true,
    }
}

/// The points a wire passes through, in graph units: output anchor, reroutes, input anchor.
pub fn points(graph: &CanvasGraph, wire: &Wire) -> Vec<Point<f32>> {
    let mut pts = Vec::with_capacity(wire.route.len() + 2);
    pts.push(geometry::anchor(
        &graph.nodes,
        Socket {
            node: wire.from.0,
            side: Side::Output,
            index: wire.from.1,
        },
    ));
    pts.extend(wire.route.iter().map(|r| graph.reroutes[*r as usize].pos));
    pts.push(geometry::anchor(
        &graph.nodes,
        Socket {
            node: wire.to.0,
            side: Side::Input,
            index: wire.to.1,
        },
    ));
    pts
}

/// Horizontal handle length of a spline segment (graph units): sockets leave and enter sideways.
fn handle(a: Point<f32>, b: Point<f32>) -> f32 {
    ((b.x - a.x).abs() * tk::canvas::WIRE_HANDLE_RATIO).max(tk::canvas::WIRE_HANDLE_MIN)
}

fn spline(a: Point<f32>, b: Point<f32>) -> Piece {
    let h = handle(a, b);
    Piece {
        a,
        c1: point(a.x + h, a.y),
        c2: point(b.x - h, b.y),
        b,
        line: false,
    }
}

/// The right-angle route between two points that leave and enter sideways: one vertical run at
/// mid-distance, or (when the input lies left of the output) out by a stub, across at mid-height
/// and in by a stub.
fn elbow(a: Point<f32>, b: Point<f32>) -> Vec<Point<f32>> {
    let stub = tk::canvas::WIRE_STUB;
    let route = if b.x - a.x >= 2.0 * stub {
        let mx = (a.x + b.x) / 2.0;
        vec![a, point(mx, a.y), point(mx, b.y), b]
    } else {
        let my = (a.y + b.y) / 2.0;
        vec![
            a,
            point(a.x + stub, a.y),
            point(a.x + stub, my),
            point(b.x - stub, my),
            point(b.x - stub, b.y),
            b,
        ]
    };
    let mut out: Vec<Point<f32>> = Vec::with_capacity(route.len());
    for p in route {
        if out.last() != Some(&p) {
            out.push(p);
        }
    }
    out
}

fn dist(a: Point<f32>, b: Point<f32>) -> f32 {
    (b.x - a.x).hypot(b.y - a.y)
}

/// A polyline with each inner corner replaced by a quarter-circle-like cubic of radius `r` (never
/// more than half of either neighbouring run).
fn fillet(q: &[Point<f32>], r: f32, out: &mut Vec<Piece>) {
    let mut cur = q[0];
    for w in q.windows(3) {
        let (p, v, n) = (w[0], w[1], w[2]);
        let (l1, l2) = (dist(p, v), dist(v, n));
        let rr = r.min(l1 / 2.0).min(l2 / 2.0);
        if rr <= 0.0 || l1 == 0.0 || l2 == 0.0 {
            out.push(line(cur, v));
            cur = v;
            continue;
        }
        let d1 = point((v.x - p.x) / l1, (v.y - p.y) / l1);
        let d2 = point((n.x - v.x) / l2, (n.y - v.y) / l2);
        let s = point(v.x - d1.x * rr, v.y - d1.y * rr);
        let e = point(v.x + d2.x * rr, v.y + d2.y * rr);
        out.push(line(cur, s));
        let k = KAPPA * rr;
        out.push(Piece {
            a: s,
            c1: point(s.x + d1.x * k, s.y + d1.y * k),
            c2: point(e.x - d2.x * k, e.y - d2.y * k),
            b: e,
            line: false,
        });
        cur = e;
    }
    out.push(line(cur, q[q.len() - 1]));
}

/// The pieces a wire is drawn and hit-tested with.
fn pieces(pts: &[Point<f32>], shape: Shape) -> Vec<Piece> {
    let mut out = Vec::with_capacity(pts.len() * 2);
    for pair in pts.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        match (shape.style, shape.simple) {
            (WireStyle::Spline, false) => out.push(spline(a, b)),
            (WireStyle::Angled, simple) => {
                let r = if simple {
                    0.0
                } else {
                    tk::canvas::WIRE_CORNER_RADIUS
                };
                fillet(&elbow(a, b), r, &mut out);
            }
            _ => out.push(line(a, b)),
        }
    }
    out
}

/// Bounds of a wire in its full shape, controls included (for the spatial index); they enclose the
/// simplified shape too.
pub fn bounds(pts: &[Point<f32>], style: WireStyle) -> Bounds<f32> {
    let (mut min, mut max) = (pts[0], pts[0]);
    for piece in pieces(
        pts,
        Shape {
            style,
            simple: false,
        },
    ) {
        for p in [piece.a, piece.c1, piece.c2, piece.b] {
            min = point(min.x.min(p.x), min.y.min(p.y));
            max = point(max.x.max(p.x), max.y.max(p.y));
        }
    }
    Bounds::from_corners(min, max)
}

fn cubic(pc: &Piece, t: f32) -> Point<f32> {
    let u = 1.0 - t;
    let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    point(
        w0 * pc.a.x + w1 * pc.c1.x + w2 * pc.c2.x + w3 * pc.b.x,
        w0 * pc.a.y + w1 * pc.c1.y + w2 * pc.c2.y + w3 * pc.b.y,
    )
}

/// The course of a wire as a line of points (graph units).
pub fn sample(pts: &[Point<f32>], shape: Shape) -> Vec<Point<f32>> {
    let n = tk::canvas::WIRE_HIT_SAMPLES;
    let mut out = vec![pts[0]];
    for piece in pieces(pts, shape) {
        if piece.line {
            out.push(piece.b);
        } else {
            out.extend((1..=n).map(|i| cubic(&piece, i as f32 / n as f32)));
        }
    }
    out
}

/// A point on the wire halfway through its middle piece (graph units): probes and labels use it.
#[cfg(feature = "dev")]
pub fn midpoint(pts: &[Point<f32>], shape: Shape) -> Point<f32> {
    let ps = pieces(pts, shape);
    cubic(&ps[ps.len() / 2], 0.5)
}

/// Distance in graph units from `p` to a wire as drawn in `shape`.
pub fn distance(pts: &[Point<f32>], p: Point<f32>, shape: Shape) -> f32 {
    let n = tk::canvas::WIRE_HIT_SAMPLES;
    let mut best = f32::MAX;
    for piece in pieces(pts, shape) {
        if piece.line {
            best = best.min(segment_distance(piece.a, piece.b, p));
            continue;
        }
        let mut prev = piece.a;
        for i in 1..=n {
            let q = cubic(&piece, i as f32 / n as f32);
            best = best.min(segment_distance(prev, q, p));
            prev = q;
        }
    }
    best
}

fn segment_distance(a: Point<f32>, b: Point<f32>, p: Point<f32>) -> f32 {
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let len2 = dx * dx + dy * dy;
    let t = if len2 == 0.0 {
        0.0
    } else {
        (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0)
    };
    let (qx, qy) = (a.x + t * dx - p.x, a.y + t * dy - p.y);
    (qx * qx + qy * qy).sqrt()
}

/// Stroke width on screen: the token scaled by zoom, never thinner than a hairline.
pub fn stroke_width(emphasis: bool, zoom: f32) -> Pixels {
    let token = if emphasis {
        Size::WireWidthEmphasis
    } else {
        Size::WireWidth
    };
    px((tk::size(token) * zoom).max(tk::size(Size::Hairline)))
}

/// A wire's ink: its socket colour, faint when simplified.
fn ink(c: tk::Rgba, shape: Shape) -> Hsla {
    theme::hsla(if shape.simple {
        c.with_alpha(c.a * tk::canvas::FAR_WIRE_OPACITY)
    } else {
        c
    })
}

/// One path per socket colour.
pub struct WireBatch {
    paths: Vec<(SocketRole, PathBuilder)>,
    width: Pixels,
    shape: Shape,
    pub wires: usize,
}

impl WireBatch {
    pub fn new(zoom: f32, shape: Shape) -> Self {
        Self {
            paths: Vec::new(),
            width: stroke_width(false, zoom),
            shape,
            wires: 0,
        }
    }

    pub fn add(
        &mut self,
        role: SocketRole,
        pts: &[Point<f32>],
        vp: &Viewport,
        canvas: Bounds<Pixels>,
    ) {
        let width = self.width;
        let slot = match self.paths.iter().position(|(r, _)| *r == role) {
            Some(i) => i,
            None => {
                self.paths.push((role, PathBuilder::stroke(width)));
                self.paths.len() - 1
            }
        };
        trace(&mut self.paths[slot].1, pts, vp, canvas, self.shape);
        self.wires += 1;
    }

    /// Paint every colour's path; returns the number of paths issued.
    pub fn paint(self, window: &mut Window) -> usize {
        let count = self.paths.len();
        for (role, builder) in self.paths {
            if let Ok(path) = builder.build() {
                window.paint_path(path, ink(tk::socket(role), self.shape));
            }
        }
        count
    }
}

pub fn trace(
    b: &mut PathBuilder,
    pts: &[Point<f32>],
    vp: &Viewport,
    canvas: Bounds<Pixels>,
    shape: Shape,
) {
    let s = |p: Point<f32>| vp.to_screen(p, canvas);
    b.move_to(s(pts[0]));
    for piece in pieces(pts, shape) {
        if piece.line {
            b.line_to(s(piece.b));
        } else {
            b.cubic_bezier_to(s(piece.b), s(piece.c1), s(piece.c2));
        }
    }
}

/// Stroke one wire on its own at emphasis width (hovered, selected, insert target, being dragged).
pub fn stroke(
    window: &mut Window,
    pts: &[Point<f32>],
    ink: Hsla,
    vp: &Viewport,
    canvas: Bounds<Pixels>,
    shape: Shape,
) {
    if pts.len() < 2 {
        return;
    }
    let mut b = PathBuilder::stroke(stroke_width(true, vp.zoom));
    trace(&mut b, pts, vp, canvas, shape);
    if let Ok(path) = b.build() {
        window.paint_path(path, ink);
    }
}

/// Paint the hovered wire over the batch at emphasis width.
pub fn paint_single(
    window: &mut Window,
    role: SocketRole,
    pts: &[Point<f32>],
    vp: &Viewport,
    canvas: Bounds<Pixels>,
    shape: Shape,
) {
    stroke(
        window,
        pts,
        theme::hsla(tk::hover_of(tk::socket(role))),
        vp,
        canvas,
        shape,
    );
}

/// The virtual links of the hovered Set or Get, drawn between the cards in the accent colour.
pub fn paint_named(
    window: &mut Window,
    graph: &CanvasGraph,
    hovered: Option<u32>,
    vp: &Viewport,
    canvas: Bounds<Pixels>,
    shape: Shape,
) {
    let Some(h) = hovered else { return };
    let ink = theme::color(tk::ColorRole::Accent);
    let mid = geometry::title_band() / 2.0;
    for &(s, g) in graph.named.iter().filter(|(s, g)| *s == h || *g == h) {
        let (Some(a), Some(b)) = (graph.nodes.get(s as usize), graph.nodes.get(g as usize)) else {
            continue;
        };
        let pts = [
            point(a.pos.x + a.width, a.pos.y + mid),
            point(b.pos.x, b.pos.y + mid),
        ];
        stroke(window, &pts, ink, vp, canvas, shape);
    }
}

/// The named wires of a projected scope as (Set, Get) card indices.
pub fn named_pairs(graph: &CanvasGraph, nodes: &NodeMap) -> Vec<(u32, u32)> {
    ScopeWires::of(nodes)
        .edges()
        .into_iter()
        .filter_map(|(s, g)| Some((graph.find(s.as_str())?, graph.find(g.as_str())?)))
        .collect()
}

/// A Set or Get card: compact, titled with its name (a title the user gave wins); a Get's name is a
/// select of the scope's Sets with the type each holds, and its output reads the type it carries.
pub fn named_view(
    view: &mut CanvasNode,
    node: &Node,
    nodes: &NodeMap,
    editor: &Editor,
    scope: &Scope,
) {
    let Some(kind) = named::kind(&node.ty) else {
        return;
    };
    let what = if kind == NamedKind::Set { "Set" } else { "Get" };
    let name = named::name_of(node).unwrap_or_default();
    if node.title.is_none() {
        view.title = if name.is_empty() {
            what.into()
        } else {
            format!("{what} · {name}").into()
        };
    }
    view.width = tk::size(Size::NodeCardWidth) * tk::canvas::NAMED_WIDTH_SHARE;
    if kind == NamedKind::Set {
        return;
    }
    let wires = ScopeWires::of(nodes);
    let value = PortName::new(named::VALUE);
    let held = |set: &NodeId| {
        editor
            .with(|s| s.port_types(scope, set))
            .inputs
            .into_iter()
            .find(|(p, _)| *p == value)
            .and_then(|(_, t)| t)
    };
    let mut picks: Vec<String> = wires
        .sets
        .iter()
        .filter(|(_, ids)| ids.len() == 1)
        .map(|(n, _)| n.clone())
        .collect();
    let mut labels: Vec<String> = wires
        .sets
        .iter()
        .filter(|(_, ids)| ids.len() == 1)
        .map(|(n, ids)| match held(&ids[0]) {
            Some(t) => format!(
                "{n} · {}",
                crate::display::type_name(&TypeExpr::Concrete(t), false)
            ),
            None => n.clone(),
        })
        .collect();
    if !name.is_empty() && !picks.contains(&name) {
        picks.insert(0, name.clone());
        labels.insert(0, format!("{name} · no Set"));
    } else if name.is_empty() && !picks.is_empty() {
        picks.insert(0, String::new());
        labels.insert(0, "Pick a Set".to_owned());
    }
    if let Some(row) = view
        .inputs
        .iter_mut()
        .find(|r| r.port.name.as_ref() == named::NAME)
        .filter(|_| !picks.is_empty())
    {
        let chosen = picks.iter().position(|p| *p == name).unwrap_or(0);
        row.widget = Some(WidgetKind::Select {
            options: labels
                .into_iter()
                .map(SharedString::from)
                .collect::<Rc<[_]>>(),
        });
        row.value = Value::Choice(chosen);
        row.picks = Some(picks.into_iter().map(SharedString::from).collect());
    }
    if let Some(t) = wires.set_of(&NodeId::new(view.id.as_ref())).and_then(held)
        && let Some(out) = view
            .outputs
            .iter_mut()
            .find(|o| o.name.as_ref() == named::VALUE)
    {
        out.label = crate::display::type_name(&TypeExpr::Concrete(t), false).into();
    }
}

impl CanvasView {
    /// Whether card `ix` is a Set or a Get, and its name.
    pub(super) fn named_kind(&self, ix: u32) -> Option<(NamedKind, String)> {
        let id = NodeId::new(
            self.shared
                .graph
                .borrow()
                .nodes
                .get(ix as usize)?
                .id
                .as_ref(),
        );
        let doc = self.editor.doc();
        let node = doc.scope_nodes(self.editor.scope())?.get(&id)?.clone();
        Some((named::kind(&node.ty)?, named::name_of(&node)?))
    }

    /// The Sets and Gets of the current scope.
    fn scope_wires(&self) -> ScopeWires {
        let doc = self.editor.doc();
        doc.scope_nodes(self.editor.scope())
            .map(ScopeWires::of)
            .unwrap_or_default()
    }

    /// Go to Set: the Set a Get reads is centred and selected.
    pub(super) fn go_to_set(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some(id) = self
            .shared
            .graph
            .borrow()
            .nodes
            .get(ix as usize)
            .map(|n| NodeId::new(n.id.as_ref()))
        else {
            return;
        };
        let wires = self.scope_wires();
        match wires.set_of(&id).cloned() {
            Some(set) => self.show_node(&set, cx),
            None if wires
                .gets
                .get(&id)
                .is_some_and(|n| wires.sets.contains_key(n)) =>
            {
                self.notice("More than one Set gives this name")
            }
            None => self.notice("No Set gives this name in this workflow"),
        }
    }

    /// Show Gets: the Gets of a Set's name become the selection, and the view fits them with the Set.
    pub(super) fn show_gets(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some((_, name)) = self.named_kind(ix) else {
            return;
        };
        let wires = self.scope_wires();
        let gets: Vec<NodeId> = wires.gets_of(&name).cloned().collect();
        if gets.is_empty() {
            self.notice(format!("No Get reads {name:?}"));
            return;
        }
        let bounds = {
            let graph = self.shared.graph.borrow();
            gets.iter()
                .filter_map(|g| graph.find(g.as_str()))
                .chain([ix])
                .map(|i| geometry::node_bounds(&graph.nodes[i as usize]))
                .reduce(|a, b| a.union(&b))
        };
        let scope = self.editor.scope().clone();
        self.select(
            SelectOp::Set(
                gets.into_iter()
                    .map(|g| Item::Node(scope.clone(), g))
                    .collect(),
            ),
            cx,
        );
        if let (Some(b), Some(canvas)) = (bounds, self.shared.bounds.get()) {
            self.viewport = Viewport::fit(b, canvas);
            self.auto_fit = None;
        }
        cx.notify();
    }

    /// Convert to Set/Get: link `w` becomes a Set beside its source (or the Set already fed by that
    /// output) and a Get beside its reader, one undo entry.
    pub(super) fn convert_to_named(&mut self, w: u32, cx: &mut Context<Self>) {
        let ends = {
            let graph = self.shared.graph.borrow();
            graph.wires.get(w as usize).map(|wire| {
                let (a, b) = (
                    &graph.nodes[wire.from.0 as usize],
                    &graph.nodes[wire.to.0 as usize],
                );
                let out = &a.outputs[wire.from.1 as usize];
                let from = OutPortRef {
                    node: NodeId::new(a.id.as_ref()),
                    port: PortName::new(out.name.as_ref()),
                };
                let to = InPortRef {
                    node: NodeId::new(b.id.as_ref()),
                    port: PortName::new(b.inputs[wire.to.1 as usize].port.name.as_ref()),
                };
                (from, to, out.label.to_string(), (a.pos, a.width), b.pos)
            })
        };
        let Some((from, to, label, (src_pos, src_width), dst_pos)) = ends else {
            return;
        };
        if is_fixed(from.node.as_str()) || is_fixed(to.node.as_str()) {
            self.notice("A link to or from the subgraph's interface stays a link");
            return;
        }
        let entry = |k: NamedKind| {
            self.editor
                .catalog()
                .entries()
                .iter()
                .find(|e| named::kind(&e.ty) == Some(k))
                .cloned()
        };
        let (Some(set_entry), Some(get_entry)) = (entry(NamedKind::Set), entry(NamedKind::Get))
        else {
            self.notice("Set and Get are not installed");
            return;
        };
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let Some(nodes) = doc.scope_nodes(&scope) else {
            return;
        };
        let wires = ScopeWires::of(nodes);
        let value = PortName::new(named::VALUE);
        let name_port = PortName::new(named::NAME);
        // A Set this output already feeds keeps its name.
        let fed = nodes.iter().find_map(|(_, n)| {
            let name = named::name_of(n).filter(|s| !s.is_empty())?;
            let feeds = named::kind(&n.ty) == Some(NamedKind::Set)
                && matches!(n.inputs.get(&value), Some(Input::Link { from: f }) if *f == from);
            (feeds && wires.sets.get(&name).is_some_and(|s| s.len() == 1)).then_some(name)
        });
        let gap = tk::size(Size::NodeColumnGap);
        let narrow = tk::size(Size::NodeCardWidth) * tk::canvas::NAMED_WIDTH_SHARE;
        let mut ops = Vec::new();
        let name = match fed {
            Some(name) => name,
            None => {
                let base = if label.trim().is_empty() {
                    from.port.to_string()
                } else {
                    label.trim().to_lowercase()
                };
                let name = (1..)
                    .map(|i| {
                        if i == 1 {
                            base.clone()
                        } else {
                            format!("{base} {i}")
                        }
                    })
                    .find(|n| !wires.sets.contains_key(n))
                    .unwrap_or(base);
                let spot = self.free_spot(
                    point(src_pos.x + src_width + gap, src_pos.y),
                    super::place::estimate(&set_entry.spec),
                );
                let id = doc.fresh_node_id(&scope);
                ops.push(EditOp::AddNode {
                    scope: scope.clone(),
                    id: Some(id.clone()),
                    ty: set_entry.ty.clone(),
                    inputs: BTreeMap::from([(
                        name_port.clone(),
                        Input::Const {
                            value: serde_json::json!(name),
                        },
                    )]),
                    pos: Some(self.placed([spot.x, spot.y])),
                    title: None,
                    props: BTreeMap::new(),
                });
                ops.push(EditOp::Connect {
                    scope: scope.clone(),
                    from: from.clone(),
                    to: InPortRef {
                        node: id,
                        port: value.clone(),
                    },
                });
                name
            }
        };
        // The document does not hold the new Set's id yet: the Get's must differ from it.
        let get_id = loop {
            let id = doc.fresh_node_id(&scope);
            if !ops
                .iter()
                .any(|op| matches!(op, EditOp::AddNode { id: Some(x), .. } if *x == id))
            {
                break id;
            }
        };
        let spot = self.free_spot(
            point(dst_pos.x - narrow - gap, dst_pos.y),
            super::place::estimate(&get_entry.spec),
        );
        ops.push(EditOp::AddNode {
            scope: scope.clone(),
            id: Some(get_id.clone()),
            ty: get_entry.ty.clone(),
            inputs: BTreeMap::from([(
                name_port,
                Input::Const {
                    value: serde_json::json!(name),
                },
            )]),
            pos: Some(self.placed([spot.x, spot.y])),
            title: None,
            props: BTreeMap::new(),
        });
        ops.push(EditOp::Connect {
            scope: scope.clone(),
            from: OutPortRef {
                node: get_id.clone(),
                port: value,
            },
            to,
        });
        let label = format!("Convert link to Set/Get {name}");
        if self
            .transact(
                Transaction {
                    ops,
                    label: Some(label),
                    coalesce: None,
                },
                cx,
            )
            .is_some()
        {
            self.select(SelectOp::Set(vec![Item::Node(scope, get_id)]), cx);
        }
    }
}

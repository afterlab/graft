//! Wires from an output socket through its reroute dots to an input socket, in one of three styles
//! (spline, angled with rounded corners, straight), built into one path per socket colour so a
//! frame issues one path per colour, not one per wire. Drawing, hit-testing, insert-on-link and
//! the spatial index all read the same pieces, so a wire is hit where it is drawn in every style
//! and level of detail. Below the compact level of detail wires are simplified (splines straight,
//! corners sharp) and faint.

use gpui_kit::*;
use graft_tokens::{self as tk, Size, SocketRole};
use serde::{Deserialize, Serialize};

use super::geometry;
use super::model::{CanvasGraph, Side, Socket, Wire};
use super::viewport::{Lod, Viewport};
use crate::theme;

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
        Self::ALL.into_iter().find(|w| w.label().eq_ignore_ascii_case(s))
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
        Self { style, simple: Lod::for_zoom(zoom) == Lod::Silhouette }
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
    Piece { a, c1: a, c2: b, b, line: true }
}

/// The points a wire passes through, in graph units: output anchor, reroutes, input anchor.
pub fn points(graph: &CanvasGraph, wire: &Wire) -> Vec<Point<f32>> {
    let mut pts = Vec::with_capacity(wire.route.len() + 2);
    pts.push(geometry::anchor(&graph.nodes, Socket { node: wire.from.0, side: Side::Output, index: wire.from.1 }));
    pts.extend(wire.route.iter().map(|r| graph.reroutes[*r as usize].pos));
    pts.push(geometry::anchor(&graph.nodes, Socket { node: wire.to.0, side: Side::Input, index: wire.to.1 }));
    pts
}

/// Horizontal handle length of a spline segment (graph units): sockets leave and enter sideways.
fn handle(a: Point<f32>, b: Point<f32>) -> f32 {
    ((b.x - a.x).abs() * tk::canvas::WIRE_HANDLE_RATIO).max(tk::canvas::WIRE_HANDLE_MIN)
}

fn spline(a: Point<f32>, b: Point<f32>) -> Piece {
    let h = handle(a, b);
    Piece { a, c1: point(a.x + h, a.y), c2: point(b.x - h, b.y), b, line: false }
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
        vec![a, point(a.x + stub, a.y), point(a.x + stub, my), point(b.x - stub, my), point(b.x - stub, b.y), b]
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
        out.push(Piece { a: s, c1: point(s.x + d1.x * k, s.y + d1.y * k), c2: point(e.x - d2.x * k, e.y - d2.y * k), b: e, line: false });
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
                let r = if simple { 0.0 } else { tk::canvas::WIRE_CORNER_RADIUS };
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
    for piece in pieces(pts, Shape { style, simple: false }) {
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
    point(w0 * pc.a.x + w1 * pc.c1.x + w2 * pc.c2.x + w3 * pc.b.x, w0 * pc.a.y + w1 * pc.c1.y + w2 * pc.c2.y + w3 * pc.b.y)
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
    let t = if len2 == 0.0 { 0.0 } else { (((p.x - a.x) * dx + (p.y - a.y) * dy) / len2).clamp(0.0, 1.0) };
    let (qx, qy) = (a.x + t * dx - p.x, a.y + t * dy - p.y);
    (qx * qx + qy * qy).sqrt()
}

/// Stroke width on screen: the token scaled by zoom, never thinner than a hairline.
pub fn stroke_width(emphasis: bool, zoom: f32) -> Pixels {
    let token = if emphasis { Size::WireWidthEmphasis } else { Size::WireWidth };
    px((tk::size(token) * zoom).max(tk::size(Size::Hairline)))
}

/// A wire's ink: its socket colour, faint when simplified.
fn ink(c: tk::Rgba, shape: Shape) -> Hsla {
    theme::hsla(if shape.simple { c.with_alpha(c.a * tk::canvas::FAR_WIRE_OPACITY) } else { c })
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
        Self { paths: Vec::new(), width: stroke_width(false, zoom), shape, wires: 0 }
    }

    pub fn add(&mut self, role: SocketRole, pts: &[Point<f32>], vp: &Viewport, canvas: Bounds<Pixels>) {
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

pub fn trace(b: &mut PathBuilder, pts: &[Point<f32>], vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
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
pub fn stroke(window: &mut Window, pts: &[Point<f32>], ink: Hsla, vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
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
pub fn paint_single(window: &mut Window, role: SocketRole, pts: &[Point<f32>], vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
    stroke(window, pts, theme::hsla(tk::hover_of(tk::socket(role))), vp, canvas, shape);
}

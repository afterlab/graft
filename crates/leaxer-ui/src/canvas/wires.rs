//! Wires: Bézier curves (straight lines in the silhouette band) from an output socket through its
//! reroute dots to an input socket, built into one path per socket colour so a frame issues one
//! path per colour, not one per wire.

use gpui_kit::*;
use leaxer_tokens::{self as tk, Size, SocketRole};

use super::geometry;
use super::model::{CanvasGraph, Side, Socket, Wire};
use super::viewport::Viewport;
use crate::theme;

/// The points a wire passes through, in graph units: output anchor, reroutes, input anchor.
pub fn points(graph: &CanvasGraph, wire: &Wire) -> Vec<Point<f32>> {
    let mut pts = Vec::with_capacity(wire.route.len() + 2);
    pts.push(geometry::anchor(&graph.nodes, Socket { node: wire.from.0, side: Side::Output, index: wire.from.1 }));
    pts.extend(wire.route.iter().map(|r| graph.reroutes[*r as usize].pos));
    pts.push(geometry::anchor(&graph.nodes, Socket { node: wire.to.0, side: Side::Input, index: wire.to.1 }));
    pts
}

/// Horizontal handle length of a segment (graph units): sockets leave and enter sideways.
fn handle(a: Point<f32>, b: Point<f32>) -> f32 {
    ((b.x - a.x).abs() * tk::canvas::WIRE_HANDLE_RATIO).max(tk::canvas::WIRE_HANDLE_MIN)
}

fn controls(a: Point<f32>, b: Point<f32>) -> (Point<f32>, Point<f32>) {
    let h = handle(a, b);
    (point(a.x + h, a.y), point(b.x - h, b.y))
}

/// Bounds of a wire including its handles (for the spatial index).
pub fn bounds(pts: &[Point<f32>]) -> Bounds<f32> {
    let (mut min, mut max) = (pts[0], pts[0]);
    let mut grow = |p: Point<f32>| {
        min = point(min.x.min(p.x), min.y.min(p.y));
        max = point(max.x.max(p.x), max.y.max(p.y));
    };
    for pair in pts.windows(2) {
        let (c1, c2) = controls(pair[0], pair[1]);
        for p in [pair[1], c1, c2] {
            grow(p);
        }
    }
    Bounds::from_corners(min, max)
}

fn cubic(a: Point<f32>, c1: Point<f32>, c2: Point<f32>, b: Point<f32>, t: f32) -> Point<f32> {
    let u = 1.0 - t;
    let (w0, w1, w2, w3) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    point(w0 * a.x + w1 * c1.x + w2 * c2.x + w3 * b.x, w0 * a.y + w1 * c1.y + w2 * c2.y + w3 * b.y)
}

/// The point halfway along a wire's middle segment (graph units).
pub fn midpoint(pts: &[Point<f32>]) -> Point<f32> {
    let i = (pts.len() - 2) / 2;
    let (c1, c2) = controls(pts[i], pts[i + 1]);
    cubic(pts[i], c1, c2, pts[i + 1], 0.5)
}

/// Distance in graph units from `p` to a wire, sampled along each segment.
pub fn distance(pts: &[Point<f32>], p: Point<f32>) -> f32 {
    let n = tk::canvas::WIRE_HIT_SAMPLES;
    let mut best = f32::MAX;
    for pair in pts.windows(2) {
        let (c1, c2) = controls(pair[0], pair[1]);
        let mut prev = pair[0];
        for i in 1..=n {
            let q = cubic(pair[0], c1, c2, pair[1], i as f32 / n as f32);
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

/// One path per socket colour.
pub struct WireBatch {
    paths: Vec<(SocketRole, PathBuilder)>,
    width: Pixels,
    straight: bool,
    pub wires: usize,
}

impl WireBatch {
    pub fn new(zoom: f32, straight: bool) -> Self {
        Self { paths: Vec::new(), width: stroke_width(false, zoom), straight, wires: 0 }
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
        trace(&mut self.paths[slot].1, pts, vp, canvas, self.straight);
        self.wires += 1;
    }

    /// Paint every colour's path; returns the number of paths issued.
    pub fn paint(self, window: &mut Window) -> usize {
        let count = self.paths.len();
        for (role, builder) in self.paths {
            if let Ok(path) = builder.build() {
                window.paint_path(path, theme::hsla(tk::socket(role)));
            }
        }
        count
    }
}

pub fn trace(b: &mut PathBuilder, pts: &[Point<f32>], vp: &Viewport, canvas: Bounds<Pixels>, straight: bool) {
    let s = |p: Point<f32>| vp.to_screen(p, canvas);
    b.move_to(s(pts[0]));
    for pair in pts.windows(2) {
        if straight {
            b.line_to(s(pair[1]));
        } else {
            let (c1, c2) = controls(pair[0], pair[1]);
            b.cubic_bezier_to(s(pair[1]), s(c1), s(c2));
        }
    }
}

/// Paint one wire on its own (the hovered wire, drawn over the batch at emphasis width).
pub fn paint_single(window: &mut Window, role: SocketRole, pts: &[Point<f32>], vp: &Viewport, canvas: Bounds<Pixels>, straight: bool) {
    let mut b = PathBuilder::stroke(stroke_width(true, vp.zoom));
    trace(&mut b, pts, vp, canvas, straight);
    if let Ok(path) = b.build() {
        window.paint_path(path, theme::hsla(tk::hover_of(tk::socket(role))));
    }
}

//! Editing paint over the canvas: selection outlines (nodes, frames, reroutes, links), dimmed
//! bypassed and muted nodes, the wire being dragged, the wire a held node would be inserted on and
//! the marquee rectangle. Everything is placed through the viewport from token geometry.

use gpui_kit::*;
use leaxer_tokens::{self as tk, ColorRole, Radius, Size, SocketRole};
use std::collections::HashSet;
use std::rc::Rc;

use super::commit::SelView;
use super::geometry;
use super::model::{CanvasGraph, Socket};
use super::viewport::Viewport;
use super::wires;
use crate::theme;

/// What the element paints beyond the document: built by the view each frame.
#[derive(Default)]
pub struct Decor {
    pub selection: Rc<SelView>,
    /// Marquee rectangle (graph units).
    pub marquee: Option<Bounds<f32>>,
    /// The wire a held node would be inserted on.
    pub insert_wire: Option<u32>,
    /// The wire being dragged: its colour and points (graph units, output end first).
    pub temp_wire: Option<(SocketRole, Vec<Point<f32>>)>,
    pub snap: Option<Socket>,
    /// The wire picked up from its input (not drawn while dragged).
    pub hidden_wire: Option<u32>,
    /// Sockets a dragged wire cannot connect to.
    pub dim: Rc<HashSet<Socket>>,
}

/// An outline `edge` px wide just outside `r`.
fn outline(window: &mut Window, r: Bounds<Pixels>, radius: Pixels, edge: Pixels, ink: Hsla) {
    let grown = r.dilate(edge / 2.0);
    window.paint_quad(quad(grown, Corners::all(radius + edge / 2.0), transparent_black(), Edges::all(edge), ink, BorderStyle::Solid));
}

fn edge() -> Pixels {
    px(tk::size(Size::SelectionEdge))
}

pub fn node(window: &mut Window, graph: &CanvasGraph, ix: u32, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    let n = &graph.nodes[ix as usize];
    let r = vp.rect_to_screen(geometry::node_bounds(n), canvas);
    let radius = px(tk::radius(Radius::Medium) * vp.zoom);
    if n.dimmed {
        window.paint_quad(quad(r, Corners::all(radius), theme::hsla(tk::color(ColorRole::Canvas).with_alpha(tk::DIM_OPACITY)), Edges::default(), transparent_black(), BorderStyle::Solid));
    }
    if d.selection.nodes.contains(&ix) {
        outline(window, r, radius, edge(), theme::color(ColorRole::Accent));
    }
}

pub fn frame_selected(window: &mut Window, graph: &CanvasGraph, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    for &f in d.selection.frames.iter() {
        let Some(frame) = graph.frames.get(f as usize) else { continue };
        let r = vp.rect_to_screen(frame.bounds, canvas);
        outline(window, r, px(tk::radius(Radius::Medium) * vp.zoom), edge(), theme::color(ColorRole::Accent));
    }
}

pub fn reroutes_selected(window: &mut Window, graph: &CanvasGraph, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    for &i in d.selection.reroutes.iter() {
        let Some(rr) = graph.reroutes.get(i as usize) else { continue };
        let dot = tk::size(Size::NodeRerouteDot) * vp.zoom;
        let c = vp.to_screen(rr.pos, canvas);
        let b = Bounds::new(point(c.x - px(dot / 2.0), c.y - px(dot / 2.0)), size(px(dot), px(dot)));
        outline(window, b, px(dot / 2.0), edge(), theme::color(ColorRole::Accent));
    }
}

fn stroke(window: &mut Window, pts: &[Point<f32>], ink: Hsla, vp: &Viewport, canvas: Bounds<Pixels>, straight: bool) {
    if pts.len() < 2 {
        return;
    }
    let mut b = PathBuilder::stroke(wires::stroke_width(true, vp.zoom));
    wires::trace(&mut b, pts, vp, canvas, straight);
    if let Ok(path) = b.build() {
        window.paint_path(path, ink);
    }
}

/// Selected links and the insert target, re-stroked at emphasis width in the accent colour.
pub fn wires(window: &mut Window, graph: &CanvasGraph, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>, straight: bool) {
    let accent = theme::color(ColorRole::Accent);
    for &w in d.selection.links.iter().chain(d.insert_wire.iter()) {
        if let Some(wire) = graph.wires.get(w as usize).filter(|_| Some(w) != d.hidden_wire) {
            stroke(window, &wires::points(graph, wire), accent, vp, canvas, straight);
        }
    }
}

pub fn temp_wire(window: &mut Window, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>, straight: bool) {
    if let Some((role, pts)) = &d.temp_wire {
        stroke(window, pts, theme::hsla(tk::socket(*role)), vp, canvas, straight);
    }
}

pub fn marquee(window: &mut Window, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    let Some(m) = d.marquee else { return };
    let r = vp.rect_to_screen(m, canvas);
    let accent = tk::color(ColorRole::Accent);
    let line = px(tk::size(Size::Hairline));
    window.paint_quad(quad(r, Corners::default(), theme::hsla(accent.with_alpha(tk::MARQUEE_FILL_OPACITY)), Edges::all(line), theme::hsla(accent), BorderStyle::Solid));
}

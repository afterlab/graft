//! Editing paint over the canvas: selection outlines (frames, reroutes, links; a node's is in `borders`), dimmed
//! muted nodes, the wire being dragged, the wire a held node would be inserted on and
//! the marquee rectangle. Everything is placed through the viewport from token geometry.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Size, SocketRole};
use std::collections::HashSet;
use std::rc::Rc;

use super::commit::SelView;
use super::geometry;
use super::model::{CanvasGraph, CanvasNode, Socket};
use super::viewport::Viewport;
use super::wires::{self, Shape};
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
    /// The row of a subgraph card the keyboard acts on.
    pub lit: Option<Socket>,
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

/// A muted node is dimmed; the mark of its selection is its border (`borders`).
pub fn dim(window: &mut Window, n: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    if n.dimmed {
        let r = vp.rect_to_screen(geometry::node_bounds(n), canvas);
        let radius = px(tk::canvas::NODE_RADIUS * vp.zoom);
        window.paint_quad(quad(r, Corners::all(radius), theme::hsla(tk::color(ColorRole::Canvas).with_alpha(tk::DIM_OPACITY)), Edges::default(), transparent_black(), BorderStyle::Solid));
    }
}

/// The lit row of a subgraph's inputs or outputs card: brighter, over the card.
pub fn lit_row(window: &mut Window, graph: &CanvasGraph, ix: u32, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    let Some(row) = d.lit.filter(|s| s.node == ix).and_then(|s| geometry::row_rect(&graph.nodes[ix as usize], s.side, s.index as usize)) else { return };
    let ink = theme::hsla(tk::color(ColorRole::Foreground).with_alpha(tk::canvas::LIT_ROW_ALPHA));
    window.paint_quad(fill(vp.rect_to_screen(row, canvas), ink));
}

pub fn frame_selected(window: &mut Window, graph: &CanvasGraph, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    for &f in d.selection.frames.iter() {
        let Some(frame) = graph.frames.get(f as usize) else { continue };
        let r = vp.rect_to_screen(frame.bounds, canvas);
        outline(window, r, px(tk::canvas::NODE_RADIUS * vp.zoom), edge(), theme::color(ColorRole::Accent));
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

/// Selected links and the insert target, re-stroked at emphasis width in the accent colour.
pub fn wires(window: &mut Window, graph: &CanvasGraph, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
    let accent = theme::color(ColorRole::Accent);
    for &w in d.selection.links.iter().chain(d.insert_wire.iter()) {
        if let Some(wire) = graph.wires.get(w as usize).filter(|_| Some(w) != d.hidden_wire) {
            wires::stroke(window, &wires::points(graph, wire), accent, vp, canvas, shape);
        }
    }
}

pub fn temp_wire(window: &mut Window, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
    if let Some((role, pts)) = &d.temp_wire {
        wires::stroke(window, pts, theme::hsla(tk::socket(*role)), vp, canvas, shape);
    }
}

pub fn marquee(window: &mut Window, d: &Decor, vp: &Viewport, canvas: Bounds<Pixels>) {
    let Some(m) = d.marquee else { return };
    let r = vp.rect_to_screen(m, canvas);
    let accent = tk::color(ColorRole::Accent);
    let line = px(tk::size(Size::Hairline));
    window.paint_quad(quad(r, Corners::default(), theme::hsla(accent.with_alpha(tk::MARQUEE_FILL_OPACITY)), Edges::all(line), theme::hsla(accent), BorderStyle::Solid));
}

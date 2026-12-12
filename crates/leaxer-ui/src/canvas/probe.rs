//! `--probe`: prints where the showcase and bounds-check nodes' controls are on screen (window logical px) whenever
//! the view or the canvas bounds change, so evidence scripts can click, type and drag on them at
//! any zoom. Positions come from the same token geometry the canvas draws with.

use gpui_kit::*;
use leaxer_tokens::{self as tk, Size, Space};

use super::controls::{Key, WidgetCache, WidgetSet};
use super::fixture::{BOUNDS_ID, SHOWCASE_ID};
use super::geometry;
use super::model::{CanvasGraph, CanvasNode, Side, WidgetKind};
use super::wires::{self, Shape};
use super::viewport::{Lod, Viewport};

/// A row as `node.input` for the probe log.
fn row_name(graph: &CanvasGraph, key: Key) -> String {
    let node = &graph.nodes[key.0 as usize];
    format!("{}.{}", node.id, node.inputs[key.1 as usize].port.name)
}

/// Prints a focus change between card fields: the newly focused row (or none) and, for the row
/// that had focus, whether its widget entity is still alive in the cache.
pub fn focus(graph: &CanvasGraph, now: Option<Key>, before: Option<Key>, cache: &WidgetCache) {
    let name = |k: Option<Key>| k.map_or_else(|| "none".to_string(), |k| row_name(graph, k));
    let before = before.map_or_else(String::new, |k| format!(" before={} before_alive={}", row_name(graph, k), cache.contains(k)));
    println!("probe focus={}{before} entities={} evicted={}", name(now), cache.len(), cache.evicted());
}

pub fn print(graph: &CanvasGraph, vp: &Viewport, canvas: Bounds<Pixels>, set: WidgetSet, shape: Shape) {
    println!(
        "probe canvas x={} y={} w={} h={} zoom={:.2} lod={} widgets={}",
        r(canvas.origin.x),
        r(canvas.origin.y),
        r(canvas.size.width),
        r(canvas.size.height),
        vp.zoom,
        Lod::for_zoom(vp.zoom).name(),
        set.name()
    );
    for id in [SHOWCASE_ID, BOUNDS_ID] {
        if let Some(ix) = graph.find(id) {
            rows(&graph.nodes[ix as usize], vp, canvas);
        }
    }
    let Some(ix) = graph.find(SHOWCASE_ID) else { return };
    let node = &graph.nodes[ix as usize];
    let out = vp.to_screen(geometry::socket_anchor(node, Side::Output, 0), canvas);
    println!("probe socket=output0 x={} y={}", r(out.x), r(out.y));
    // A wire whose midpoint is on screen and clear of every node (for the hover check).
    let vis = vp.visible(canvas);
    let clear = graph.wires.iter().enumerate().find_map(|(i, w)| {
        let m = wires::midpoint(&wires::points(graph, w), shape);
        let free = vis.contains(&m) && !graph.nodes.iter().any(|n| geometry::node_bounds(n).dilate(geometry::row_height()).contains(&m));
        free.then_some((i, m))
    });
    if let Some((i, m)) = clear {
        let s = vp.to_screen(m, canvas);
        println!("probe wire={i} x={} y={}", r(s.x), r(s.y));
    }
}

/// Nodes on screen (at most this many are listed, so a zoomed-out fixture stays readable).
const NODES_LISTED: usize = 60;

/// `--probe` for gesture scripts: every visible node's title band and sockets, and every visible
/// link's midpoint, in window logical px.
pub fn nodes(graph: &CanvasGraph, visible: &[u32], vp: &Viewport, canvas: Bounds<Pixels>, shape: Shape) {
    if visible.len() > NODES_LISTED {
        println!("probe nodes visible={} (not listed)", visible.len());
        return;
    }
    for &ix in visible {
        let n = &graph.nodes[ix as usize];
        let b = vp.rect_to_screen(geometry::node_bounds(n), canvas);
        let title_y = b.origin.y + px(geometry::title_band() * vp.zoom / 2.0);
        let colour = n.label.map_or_else(|| "none".to_owned(), |l| format!("label{l}"));
        println!(
            "probe node={} title_x={} title_y={} x={} y={} w={} h={} collapsed={} locked={} colour={colour} size={}x{} saved_height={}",
            n.id,
            r(b.center().x),
            r(title_y),
            r(b.origin.x),
            r(b.origin.y),
            r(b.size.width),
            r(b.size.height),
            n.collapsed,
            n.locked,
            n.width,
            geometry::node_height(n),
            n.height.map_or_else(|| "none".to_owned(), |h| h.to_string())
        );
        let outs = n.outputs.iter().enumerate().map(|(i, p)| (Side::Output, i, &p.name));
        let ins = n.inputs.iter().enumerate().filter(|(i, _)| geometry::input_visible(n, *i)).map(|(i, row)| (Side::Input, i, &row.port.name));
        for (side, i, name) in outs.chain(ins) {
            let s = vp.to_screen(geometry::socket_anchor(n, side, i), canvas);
            let dir = if side == Side::Output { "out" } else { "in" };
            println!("probe socket={}.{dir}.{name} x={} y={}", n.id, r(s.x), r(s.y));
        }
        controls(n, vp, canvas);
        if let Some(m) = geometry::media_rect(n) {
            let s = vp.rect_to_screen(m, canvas);
            println!("probe media={} x={} y={} w={} h={}", n.id, r(s.origin.x), r(s.origin.y), r(s.size.width), r(s.size.height));
        }
    }
    let vis = vp.visible(canvas);
    for w in &graph.wires {
        let m = wires::midpoint(&wires::points(graph, w), shape);
        if vis.contains(&m) {
            let s = vp.to_screen(m, canvas);
            let dst = &graph.nodes[w.to.0 as usize];
            println!("probe link={}:{} x={} y={}", dst.id, dst.inputs[w.to.1 as usize].port.name, r(s.x), r(s.y));
        }
    }
    for rr in &graph.reroutes {
        if vis.contains(&rr.pos) {
            let s = vp.to_screen(rr.pos, canvas);
            println!("probe reroute={} x={} y={}", rr.id, r(s.x), r(s.y));
        }
    }
    for f in &graph.frames {
        let b = vp.rect_to_screen(f.bounds, canvas);
        let title_y = b.origin.y + px(geometry::title_band() * vp.zoom / 2.0);
        println!("probe frame={} title_x={} title_y={} right={} bottom={}", f.id, r(b.origin.x + px(geometry::row_inset() * vp.zoom)), r(title_y), r(b.right()), r(b.bottom()));
    }
}

fn r(v: Pixels) -> i32 {
    f32::from(v).round() as i32
}

/// Screen centres of a node's controls, its fold row and its error-band buttons.
fn controls(n: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    for (i, row) in n.inputs.iter().enumerate().filter(|(i, _)| geometry::input_visible(n, *i)) {
        let Some(kind) = row.widget.as_ref().filter(|_| !row.linked) else { continue };
        let c = vp.rect_to_screen(geometry::control_rect(n, i), canvas).center();
        println!("probe control={}.{} kind={} x={} y={}", n.id, row.port.name, kind.name(), r(c.x), r(c.y));
    }
    if let Some(b) = geometry::fold_rect(n) {
        let c = vp.to_screen(point(b.origin.x + geometry::row_inset() + tk::size(Size::NodeStepButton), b.center().y), canvas);
        println!("probe fold={} x={} y={}", n.id, r(c.x), r(c.y));
    }
    if let (Some(b), Some((_, first, _))) = (geometry::issue_rect(n), n.band()) {
        let pad = tk::space(Space::S);
        let y = b.origin.y + b.size.height - pad - tk::size(Size::NodeControl) / 2.0;
        let fix_w = first.fix.as_ref().map_or(0.0, |(t, _)| t.chars().count() as f32 * tk::font(tk::canvas::NODE_LABEL_TYPE).size * tk::canvas::PROSE_ADVANCE + 2.0 * pad + tk::space(Space::Xs));
        if first.fix.is_some() {
            let c = vp.to_screen(point(b.origin.x + pad + 4.0 * tk::space(Space::Xs), y), canvas);
            println!("probe issue-fix={} x={} y={}", n.id, r(c.x), r(c.y));
        }
        let c = vp.to_screen(point(b.origin.x + pad + fix_w + 3.0 * tk::space(Space::S), y), canvas);
        println!("probe issue-log={} x={} y={}", n.id, r(c.x), r(c.y));
    }
}

/// One line per widget row of a probed node: its control span (and slider track) on screen.
fn rows(node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    let (left, right) = geometry::widget_span(node);
    let (t0, t1) = geometry::slider_track_span(node);
    for (i, row) in node.inputs.iter().enumerate() {
        let Some(kind) = row.widget.as_ref().filter(|_| geometry::input_visible(node, i)) else { continue };
        let y = geometry::control_rect(node, i).center().y;
        let a = vp.to_screen(point(left, y), canvas);
        let b = vp.to_screen(point(right, y), canvas);
        let track = match kind {
            WidgetKind::Slider { .. } => {
                let (ta, tb) = (vp.to_screen(point(t0, y), canvas), vp.to_screen(point(t1, y), canvas));
                format!(" track_x0={} track_x1={}", r(ta.x), r(tb.x))
            }
            _ => String::new(),
        };
        println!("probe row={} kind={} x0={} x1={} y={}{track}", row.port.name, kind.name(), r(a.x), r(b.x), r(a.y));
    }
}

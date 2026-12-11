//! `--probe`: prints where the showcase node's controls are on screen (window logical px) whenever
//! the view or the canvas bounds change, so evidence scripts can click, type and drag on them at
//! any zoom. Positions come from the same token geometry the canvas draws with.

use gpui_kit::*;

use super::controls::WidgetSet;
use super::fixture::SHOWCASE_ID;
use super::geometry;
use super::model::{CanvasGraph, WidgetKind};
use super::viewport::{Lod, Viewport};

pub fn print(graph: &CanvasGraph, vp: &Viewport, canvas: Bounds<Pixels>, set: WidgetSet) {
    let r = |v: Pixels| f32::from(v).round() as i32;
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
    let Some(ix) = graph.find(SHOWCASE_ID) else { return };
    let node = &graph.nodes[ix as usize];
    let (left, right) = geometry::widget_span(node);
    let (t0, t1) = geometry::slider_track_span(node);
    for (i, row) in node.inputs.iter().enumerate() {
        let Some(kind) = row.widget.as_ref() else { continue };
        let y = geometry::row_top(node, geometry::input_row(node, i)) + geometry::row_height() / 2.0;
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

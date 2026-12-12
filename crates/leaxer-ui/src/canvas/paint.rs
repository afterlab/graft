//! Painted parts of the canvas: grid, frames, node cards below the full level of detail, sockets
//! and reroute dots. Everything is placed from token geometry through the viewport.

use gpui_kit::*;
use leaxer_tokens::canvas::socket;
use leaxer_tokens::{self as tk, ColorRole, Radius, Size, SocketShape, Space, TypeRole};

use super::geometry::{self as geo, row_height, title_band};
use super::model::{CanvasGraph, CanvasNode, Frame, Reroute, Side, Socket, WidgetKind, slider_frac};
use super::viewport::Viewport;
use crate::icons::Icon;
use crate::theme;

fn scaled(v: f32, zoom: f32) -> Pixels {
    px(v * zoom)
}

/// One painted line of text in a type role at the canvas zoom (skipped when too small to read).
/// `right` aligns the text's end to `origin.x`. Returns whether anything was painted.
pub fn text(window: &mut Window, cx: &mut App, s: &SharedString, role: TypeRole, size: Pixels, origin: Point<Pixels>, ink: Hsla, right: bool) -> bool {
    if size < px(tk::canvas::MIN_TEXT_PX) || s.is_empty() {
        return false;
    }
    let f = tk::font(role);
    let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
    let run = TextRun { len: s.len(), font, color: ink, background_color: None, underline: None, strikethrough: None };
    let line = window.text_system().shape_line(s.clone(), size, &[run], None);
    let line_height = size * (f.line_height / f.size);
    let x = if right { origin.x - line.width } else { origin.x };
    line.paint(point(x, origin.y - line_height / 2.0), line_height, TextAlign::Left, None, window, cx).is_ok()
}

fn rounded(bounds: Bounds<Pixels>, radius: Pixels, bg: Hsla, border: Option<Hsla>) -> PaintQuad {
    let (width, color) = match border {
        Some(c) => (px(tk::size(Size::Hairline)), c),
        None => (Pixels::ZERO, transparent_black()),
    };
    quad(bounds, Corners::all(radius), bg, Edges::all(width), color, BorderStyle::Solid)
}

pub fn grid(window: &mut Window, canvas: Bounds<Pixels>, vp: &Viewport) {
    window.paint_quad(fill(canvas, theme::color(ColorRole::Canvas)));
    let cell = tk::size(Size::NodeGrid);
    let major = cell * tk::canvas::GRID_MAJOR_EVERY as f32;
    let min_gap = tk::canvas::GRID_MINOR_MIN_SPACING;
    let mut step = if cell * vp.zoom >= min_gap { cell } else { major };
    while step * vp.zoom < min_gap {
        step *= 2.0;
    }
    let vis = vp.visible(canvas);
    let line = px(tk::size(Size::Hairline));
    let (minor_ink, major_ink) = (theme::hsla(tk::canvas::grid_minor()), theme::hsla(tk::canvas::grid_major()));
    let is_major = |v: f32| (v / major).round() * major == v;
    let mut x = (vis.origin.x / step).floor() * step;
    while x <= vis.origin.x + vis.size.width {
        let sx = vp.to_screen(point(x, 0.0), canvas).x;
        let ink = if is_major(x) { major_ink } else { minor_ink };
        window.paint_quad(fill(Bounds::new(point(sx, canvas.origin.y), size(line, canvas.size.height)), ink));
        x += step;
    }
    let mut y = (vis.origin.y / step).floor() * step;
    while y <= vis.origin.y + vis.size.height {
        let sy = vp.to_screen(point(0.0, y), canvas).y;
        let ink = if is_major(y) { major_ink } else { minor_ink };
        window.paint_quad(fill(Bounds::new(point(canvas.origin.x, sy), size(canvas.size.width, line)), ink));
        y += step;
    }
}

pub fn frame(window: &mut Window, cx: &mut App, f: &Frame, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(f.bounds, canvas);
    let label = tk::color(ColorRole::Label(f.label));
    let radius = scaled(tk::radius(Radius::Medium), vp.zoom);
    window.paint_quad(rounded(
        r,
        radius,
        theme::hsla(label.with_alpha(tk::canvas::FRAME_FILL_OPACITY)),
        Some(theme::hsla(label.with_alpha(tk::canvas::FRAME_BORDER_OPACITY))),
    ));
    let size = theme::zoomed_font_px(TypeRole::UiSmallStrong, vp.zoom).max(px(tk::canvas::FRAME_TITLE_MIN_PX));
    let pad = scaled(tk::space(Space::S), vp.zoom);
    let at = point(r.origin.x + pad, r.origin.y + scaled(title_band() / 2.0, vp.zoom));
    text(window, cx, &f.title, TypeRole::UiSmallStrong, size, at, theme::hsla(label), false);
}

/// A node's title band and body fills: the surface roles, tinted by its colour when it has one.
pub fn fills(label: Option<u8>) -> (Hsla, Hsla) {
    let (title, body) = (tk::color(tk::canvas::NODE_TITLE_ROLE), tk::color(tk::canvas::NODE_BODY_ROLE));
    match label {
        Some(n) => {
            let c = tk::color(ColorRole::Label(n));
            (theme::hsla(title.mix(c, tk::canvas::NODE_TINT_TITLE)), theme::hsla(body.mix(c, tk::canvas::NODE_TINT_BODY)))
        }
        None => (theme::hsla(title), theme::hsla(body)),
    }
}

/// The card body and title band (every painted level of detail starts with this). A collapsed
/// node is all title band.
fn card(window: &mut Window, r: Bounds<Pixels>, zoom: f32, border: bool, label: Option<u8>) {
    let radius = scaled(tk::radius(Radius::Medium), zoom);
    let border = border.then(|| theme::color(ColorRole::Border));
    let (title, body) = fills(label);
    window.paint_quad(rounded(r, radius, body, border));
    let band_h = scaled(title_band(), zoom);
    let low = if band_h >= r.size.height { radius } else { Pixels::ZERO };
    let band = Bounds::new(r.origin, size(r.size.width, band_h.min(r.size.height)));
    let corners = Corners { top_left: radius, top_right: radius, bottom_left: low, bottom_right: low };
    window.paint_quad(quad(band, corners, title, Edges::default(), transparent_black(), BorderStyle::Solid));
}

pub fn silhouette(window: &mut Window, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    card(window, vp.rect_to_screen(geo::node_bounds(node), canvas), vp.zoom, false, node.label);
}

/// The lock glyph of a locked node, at the right end of its title band (skipped when too small).
pub fn lock_glyph(window: &mut Window, cx: &mut App, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    let side = tk::size(Size::IconSmall) * vp.zoom;
    if !node.locked || side < tk::canvas::MIN_TEXT_PX {
        return;
    }
    let pad = tk::space(Space::S);
    let c = vp.to_screen(point(node.pos.x + node.width - pad - tk::size(Size::IconSmall) / 2.0, node.pos.y + title_band() / 2.0), canvas);
    let b = Bounds::new(point(c.x - px(side / 2.0), c.y - px(side / 2.0)), size(px(side), px(side)));
    let glyph = Icon::Lock;
    window.paint_svg(b, glyph.path().into(), Some(glyph.svg_bytes()), TransformationMatrix::unit(), theme::color(ColorRole::Muted), cx).ok();
}

/// A node at the compact level of detail: title, labels and values painted, no widget entities.
pub fn compact(window: &mut Window, cx: &mut App, graph: &CanvasGraph, ix: u32, vp: &Viewport, canvas: Bounds<Pixels>) {
    let node = &graph.nodes[ix as usize];
    let z = vp.zoom;
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    card(window, r, z, true, node.label);
    let s = |p: Point<f32>| vp.to_screen(p, canvas);
    let inset = geo::row_inset();
    let size_of = |role: TypeRole| theme::zoomed_font_px(role, z);
    window.with_content_mask(Some(ContentMask { bounds: r }), |window| {
        let title_at = s(point(node.pos.x + tk::space(Space::S), node.pos.y + title_band() / 2.0));
        text(window, cx, &node.title, TypeRole::Ui, size_of(TypeRole::Ui), title_at, theme::color(ColorRole::Foreground), false);
        if node.collapsed {
            return;
        }
        let (muted, value_ink) = (theme::color(ColorRole::Muted), theme::color(ColorRole::Foreground));
        for (i, port) in node.outputs.iter().enumerate() {
            let y = geo::row_top(node, i) + row_height() / 2.0;
            let at = s(point(node.pos.x + node.width - inset, y));
            text(window, cx, &port.name, TypeRole::UiSmall, size_of(TypeRole::UiSmall), at, muted, true);
        }
        let (left, right) = geo::widget_span(node);
        for (i, row) in node.inputs.iter().enumerate() {
            let y = geo::row_top(node, geo::input_row(node, i)) + row_height() / 2.0;
            text(window, cx, &row.port.name, TypeRole::UiSmall, size_of(TypeRole::UiSmall), s(point(node.pos.x + inset, y)), muted, false);
            let Some(kind) = row.widget.as_ref().filter(|_| graph.input_link(ix, i as u16).is_none()) else { continue };
            let field = vp.rect_to_screen(geo::control_rect(node, i), canvas);
            let radius = scaled(tk::radius(Radius::Small), z);
            let value = row.value.display(Some(kind));
            let pad = tk::space(Space::Xs);
            match kind {
                WidgetKind::Slider { min, max, .. } => {
                    let (t0, t1) = geo::slider_track_span(node);
                    let th = tk::size(Size::SliderTrack);
                    let track = Bounds::from_corners(s(point(t0, y - th / 2.0)), s(point(t1, y + th / 2.0)));
                    let full = scaled(tk::radius(Radius::Full), z);
                    window.paint_quad(rounded(track, full, theme::color(ColorRole::Field), None));
                    let frac = slider_frac(row.value.as_f64(), *min, *max);
                    let filled = Bounds::new(track.origin, size(track.size.width * frac, track.size.height));
                    window.paint_quad(rounded(filled, full, theme::color(ColorRole::Accent), None));
                    text(window, cx, &value, TypeRole::Value, size_of(TypeRole::Value), s(point(right, y)), value_ink, true);
                }
                WidgetKind::Toggle => {
                    let (tw, tt, kd) = (tk::size(Size::ToggleTrackWidth), tk::size(Size::ToggleTrackHeight), tk::size(Size::ToggleKnob));
                    let on = row.value == super::model::Value::Bool(true);
                    let track = Bounds::from_corners(s(point(right - tw, y - tt / 2.0)), s(point(right, y + tt / 2.0)));
                    let ink = if on { ColorRole::Accent } else { ColorRole::Field };
                    let full = scaled(tk::radius(Radius::Full), z);
                    window.paint_quad(rounded(track, full, theme::color(ink), None));
                    let inset = (tt - kd) / 2.0;
                    let kx = if on { right - inset - kd } else { right - tw + inset };
                    let knob = Bounds::from_corners(s(point(kx, y - kd / 2.0)), s(point(kx + kd, y + kd / 2.0)));
                    window.paint_quad(rounded(knob, full, theme::color(ColorRole::Foreground), None));
                }
                _ => {
                    window.paint_quad(rounded(field, radius, theme::color(ColorRole::Field), None));
                    window.with_content_mask(Some(ContentMask { bounds: field }), |window| {
                        text(window, cx, &value, TypeRole::Value, size_of(TypeRole::Value), s(point(left + pad, y)), value_ink, false);
                    });
                }
            }
        }
    });
}

/// The sockets of one node: shape and colour from the socket palette, faded when optional and
/// unconnected or when a dragged wire cannot connect to them (`dim`), enlarged when hovered or
/// snapped to.
pub fn sockets(window: &mut Window, graph: &CanvasGraph, ix: u32, vp: &Viewport, canvas: Bounds<Pixels>, hovered: Option<Socket>, dim: &std::collections::HashSet<Socket>) {
    let node = &graph.nodes[ix as usize];
    let outputs = node.outputs.iter().enumerate().map(|(i, p)| (Side::Output, i, p, graph.output_used(ix, i as u16)));
    let inputs = node.inputs.iter().enumerate().map(|(i, r)| (Side::Input, i, &r.port, graph.input_link(ix, i as u16).is_some()));
    for (side, i, port, connected) in outputs.chain(inputs) {
        let here = Socket { node: ix, side, index: i as u16 };
        let token = if hovered == Some(here) { Size::NodeSocketDotHover } else { Size::NodeSocketDot };
        let mut ink = tk::socket(port.role);
        if port.optional && !connected {
            ink = ink.with_alpha(tk::UNCONNECTED_OPTIONAL_OPACITY);
        }
        if dim.contains(&here) {
            ink = ink.with_alpha(ink.a * (1.0 - tk::DIM_OPACITY));
        }
        dot(window, vp.to_screen(geo::socket_anchor(node, side, i), canvas), tk::size(token) * vp.zoom, port.shape, theme::hsla(ink));
    }
}

fn dot(window: &mut Window, c: Point<Pixels>, d: f32, shape: SocketShape, ink: Hsla) {
    let r = Bounds::new(point(c.x - px(d / 2.0), c.y - px(d / 2.0)), size(px(d), px(d)));
    let round = px(d / 2.0);
    match shape {
        SocketShape::Circle => window.paint_quad(rounded(r, round, ink, None)),
        SocketShape::Square => window.paint_quad(rounded(r, px(d * socket::SQUARE_RADIUS), ink, None)),
        SocketShape::Ring => {
            let stroke = Edges::all(px(d * socket::RING_STROKE));
            window.paint_quad(quad(r, Corners::all(round), transparent_black(), stroke, ink, BorderStyle::Solid));
            let inner = d * socket::RING_CORE;
            let ir = Bounds::new(point(c.x - px(inner / 2.0), c.y - px(inner / 2.0)), size(px(inner), px(inner)));
            window.paint_quad(rounded(ir, px(inner / 2.0), ink, None));
        }
        SocketShape::NotchedCircle => {
            window.paint_quad(rounded(r, round, ink, None));
            let (nw, nh) = (d * socket::NOTCH_WIDTH, d * socket::NOTCH_DEPTH);
            let notch = Bounds::new(point(c.x - px(nw / 2.0), r.origin.y), size(px(nw), px(nh)));
            window.paint_quad(fill(notch, theme::color(tk::canvas::NODE_BODY_ROLE)));
        }
    }
}

pub fn reroute(window: &mut Window, r: &Reroute, vp: &Viewport, canvas: Bounds<Pixels>) {
    let d = tk::size(Size::NodeRerouteDot) * vp.zoom;
    let c = vp.to_screen(r.pos, canvas);
    let b = Bounds::new(point(c.x - px(d / 2.0), c.y - px(d / 2.0)), size(px(d), px(d)));
    window.paint_quad(rounded(b, px(d / 2.0), theme::hsla(tk::socket(r.role)), Some(theme::color(ColorRole::Canvas))));
}

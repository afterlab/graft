//! Painted parts of the canvas: grid, frames, node cards below the full level of detail, sockets
//! and reroute dots. Everything is placed from token geometry through the viewport.

use std::ops::Range;

use gpui_kit::*;
use graft_tokens::canvas::socket;
use graft_tokens::{self as tk, ColorRole, Radius, Size, SocketShape, Space, TypeRole};

use super::geometry::{self as geo, title_band};
use super::model::{CanvasGraph, CanvasNode, Frame, Reroute, Side, Socket};
use super::viewport::Viewport;
use crate::icons::Icon;
use crate::theme;

pub(super) fn scaled(v: f32, zoom: f32) -> Pixels {
    px(v * zoom)
}

/// One painted line of text in a type role at the canvas zoom (skipped when too small to read).
/// `right` aligns the text's end to `origin.x`. Returns whether anything was painted.
pub fn text(window: &mut Window, cx: &mut App, s: &SharedString, role: TypeRole, size: Pixels, origin: Point<Pixels>, ink: Hsla, right: bool) -> bool {
    text_fit(window, cx, s, role, size, origin, ink, right, None)
}

/// A painted line is one line (shaping refuses a line break): a text of several lines shows them joined.
pub fn one_line(s: &SharedString) -> SharedString {
    if s.contains(['\n', '\r']) { s.replace(['\r', '\n'], " ").into() } else { s.clone() }
}

fn shape(window: &mut Window, s: &SharedString, role: TypeRole, size: Pixels, ink: Hsla) -> ShapedLine {
    let s = &one_line(s);
    let f = tk::font(role);
    let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
    let run = TextRun { len: s.len(), font, color: ink, background_color: None, underline: None, strikethrough: None };
    window.text_system().shape_line(s.clone(), size, &[run], None)
}

/// A line of a text whose `marks` have their own colour and line under them, from `origin` on (not cut).
#[allow(clippy::too_many_arguments)]
pub fn text_marked(window: &mut Window, cx: &mut App, s: &SharedString, marks: &[(Range<usize>, HighlightStyle)], role: TypeRole, size: Pixels, origin: Point<Pixels>, ink: Hsla) {
    if size < px(tk::canvas::MIN_TEXT_PX) || s.is_empty() {
        return;
    }
    let f = tk::font(role);
    let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
    let line = window.text_system().shape_line(s.clone(), size, &runs(s.len(), &font, ink, marks), None);
    let line_height = size * (f.line_height / f.size);
    line.paint(point(origin.x, origin.y - line_height / 2.0), line_height, TextAlign::Left, None, window, cx).ok();
}

/// The runs of a line of `len` bytes: `marks`, in order, and what is between them in `ink`.
fn runs(len: usize, font: &Font, ink: Hsla, marks: &[(Range<usize>, HighlightStyle)]) -> Vec<TextRun> {
    let run = |len: usize, mark: HighlightStyle| TextRun { len, font: font.clone(), color: mark.color.unwrap_or(ink), background_color: None, underline: mark.underline, strikethrough: None };
    let mut out = Vec::new();
    let mut at = 0;
    for (range, mark) in marks {
        out.push(run(range.start - at, HighlightStyle::default()));
        out.push(run(range.len(), *mark));
        at = range.end;
    }
    out.push(run(len - at, HighlightStyle::default()));
    out.retain(|r| r.len > 0);
    out
}

/// `text`, cut with an ellipsis to at most `max` wide (the way a live card truncates its text), so a
/// painted line never runs past the box it belongs to.
#[allow(clippy::too_many_arguments)]
pub fn text_fit(window: &mut Window, cx: &mut App, s: &SharedString, role: TypeRole, size: Pixels, origin: Point<Pixels>, ink: Hsla, right: bool, max: Option<Pixels>) -> bool {
    if size < px(tk::canvas::MIN_TEXT_PX) || s.is_empty() {
        return false;
    }
    let mut line = shape(window, s, role, size, ink);
    if let Some(max) = max.filter(|m| line.width > *m) {
        // The longest prefix (with an ellipsis) that fits, found by halving: a few shapes, not one per character.
        let ends: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        let cut = |n: usize| -> SharedString { (s[..ends.get(n).copied().unwrap_or(s.len())].trim_end().to_owned() + "\u{2026}").into() };
        let (mut lo, mut hi) = (0usize, ends.len());
        let mut best = None;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let shaped = shape(window, &cut(mid), role, size, ink);
            if shaped.width <= max {
                best = Some(shaped);
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        match best.or_else(|| Some(shape(window, &cut(0), role, size, ink)).filter(|l| l.width <= max)) {
            Some(l) => line = l,
            None => return false,
        }
    }
    let f = tk::font(role);
    let line_height = size * (f.line_height / f.size);
    let x = if right { origin.x - line.width } else { origin.x };
    line.paint(point(x, origin.y - line_height / 2.0), line_height, TextAlign::Left, None, window, cx).is_ok()
}

/// [`text_fit`] for file names: a name too wide loses its start ("…pred-v2.safetensors"), as the live card shows it.
pub fn text_fit_start(window: &mut Window, cx: &mut App, s: &SharedString, role: TypeRole, size: Pixels, origin: Point<Pixels>, ink: Hsla, max: Pixels) -> bool {
    if size < px(tk::canvas::MIN_TEXT_PX) || s.is_empty() {
        return false;
    }
    let mut line = shape(window, s, role, size, ink);
    if line.width > max {
        // The longest tail (after an ellipsis) that fits, found by halving.
        let starts: Vec<usize> = s.char_indices().map(|(i, _)| i).collect();
        let cut = |n: usize| -> SharedString { format!("\u{2026}{}", s[starts.get(starts.len() - n.min(starts.len())).copied().unwrap_or(s.len())..].trim_start()).into() };
        let (mut lo, mut hi) = (0usize, starts.len());
        let mut best = None;
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            let shaped = shape(window, &cut(mid), role, size, ink);
            if shaped.width <= max {
                best = Some(shaped);
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        match best.or_else(|| Some(shape(window, &cut(0), role, size, ink)).filter(|l| l.width <= max)) {
            Some(l) => line = l,
            None => return false,
        }
    }
    let f = tk::font(role);
    let line_height = size * (f.line_height / f.size);
    line.paint(point(origin.x, origin.y - line_height / 2.0), line_height, TextAlign::Left, None, window, cx).is_ok()
}

/// A small chip whose right edge is at `right` (vertical centre `right.y`): the model architecture or
/// "missing" note, painted like the live card's. Returns its width.
pub fn chip(window: &mut Window, cx: &mut App, label: &SharedString, size: Pixels, right: Point<Pixels>, zoom: f32) -> Pixels {
    let role = TypeRole::UiSmall;
    let muted = theme::color(ColorRole::Muted);
    let line = shape(window, label, role, size, muted);
    let pad = scaled(tk::space(Space::Xs), zoom);
    let h = size * (tk::font(role).line_height / tk::font(role).size);
    let w = line.width + pad * 2.0;
    let r = Bounds::new(point(right.x - w, right.y - h / 2.0), gpui_kit::size(w, h));
    window.paint_quad(rounded(r, scaled(tk::radius(Radius::Small), zoom), theme::color(ColorRole::SurfaceRaised), None));
    if size >= px(tk::canvas::MIN_TEXT_PX) {
        line.paint(point(r.origin.x + pad, r.origin.y), h, TextAlign::Left, None, window, cx).ok();
    }
    w
}

pub(super) fn rounded(bounds: Bounds<Pixels>, radius: Pixels, bg: Hsla, border: Option<Hsla>) -> PaintQuad {
    let (width, color) = match border {
        Some(c) => (px(tk::size(Size::Hairline)), c),
        None => (Pixels::ZERO, transparent_black()),
    };
    quad(bounds, Corners::all(radius), bg, Edges::all(width), color, BorderStyle::Solid)
}

/// The canvas background: a flat fill and one dot per grid cell (every second, fourth, … cell when the
/// cells get too close on screen). The dots fade with a vignette fixed to the viewport (full strength in
/// the middle, nothing at the edges, elliptical with the viewport's aspect) and towards far zoom. Dots sit
/// on whole device pixels so they stay crisp.
pub fn grid(window: &mut Window, canvas: Bounds<Pixels>, vp: &Viewport, dots: bool) {
    window.paint_quad(fill(canvas, theme::color(ColorRole::Canvas)));
    let fade = tk::canvas::grid_fade(vp.zoom);
    if fade <= 0.0 || !dots {
        return;
    }
    let mut step = tk::size(Size::NodeGrid);
    while step * vp.zoom < tk::canvas::GRID_MINOR_MIN_SPACING {
        step *= 2.0;
    }
    let scale = window.scale_factor();
    let side = (tk::canvas::GRID_DOT * scale).round().max(1.0) / scale;
    let device = |v: Pixels| px((f32::from(v) * scale).round() / scale);
    let (cx, cy) = (f32::from(canvas.center().x), f32::from(canvas.center().y));
    let (hw, hh) = (f32::from(canvas.size.width) / 2.0, f32::from(canvas.size.height) / 2.0);
    let outer = tk::canvas::GRID_VIGNETTE_OUTER;
    let ink = theme::hsla(tk::canvas::GRID_DOT_INK);
    let vis = vp.visible(canvas);
    let mut y = (vis.origin.y / step).floor() * step;
    while y <= vis.origin.y + vis.size.height {
        let sy = vp.to_screen(point(0.0, y), canvas).y;
        let v = (f32::from(sy) - cy) / hh;
        y += step;
        if v.abs() >= outer {
            continue;
        }
        // Only the stretch of the row inside the vignette's outer ellipse.
        let reach = hw * (outer * outer - v * v).sqrt();
        let (left, right) = (vp.to_graph(point(px(cx - reach), sy), canvas).x, vp.to_graph(point(px(cx + reach), sy), canvas).x);
        let mut x = (left.max(vis.origin.x) / step).ceil() * step;
        while x <= right.min(vis.origin.x + vis.size.width) {
            let at = vp.to_screen(point(x, y - step), canvas);
            x += step;
            let strength = tk::canvas::grid_vignette((f32::from(at.x) - cx) / hw, v) * fade;
            if strength < 0.01 {
                continue;
            }
            let r = Bounds::new(point(device(at.x - px(side / 2.0)), device(at.y - px(side / 2.0))), size(px(side), px(side)));
            window.paint_quad(fill(r, ink.opacity(strength)));
        }
    }
}

/// `title` is false while a rename field stands in for the title.
pub fn frame(window: &mut Window, cx: &mut App, f: &Frame, title: bool, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(f.bounds, canvas);
    let label = tk::color(ColorRole::Label(f.label));
    let radius = scaled(tk::canvas::NODE_RADIUS, vp.zoom);
    let fill = theme::hsla(label.with_alpha(tk::canvas::FRAME_FILL_OPACITY));
    let line = theme::hsla(label.with_alpha(tk::canvas::FRAME_BORDER_OPACITY));
    window.paint_quad(quad(r, Corners::all(radius), fill, Edges::all(border_width(vp.zoom)), line, BorderStyle::Solid));
    let size = theme::zoomed_font_px(TypeRole::UiSmallStrong, vp.zoom).max(px(tk::canvas::FRAME_TITLE_MIN_PX));
    let pad = scaled(tk::space(Space::S), vp.zoom);
    let at = point(r.origin.x + pad, r.origin.y + scaled(title_band() / 2.0, vp.zoom));
    if title {
        // A bypassed or muted frame says so after its title (Z1).
        let shown: SharedString = if f.mode.is_active() { f.title.clone() } else { format!("{} · {}", f.title, f.mode.label()).into() };
        text(window, cx, &shown, TypeRole::UiSmallStrong, size, at, theme::hsla(label), false);
    }
    // A locked frame shows the lock glyph at the right end of its title band.
    let side = tk::size(Size::IconSmall) * vp.zoom;
    if f.locked && side >= tk::canvas::MIN_TEXT_PX {
        let c = point(r.right() - pad - px(side / 2.0), at.y);
        let b = Bounds::new(point(c.x - px(side / 2.0), c.y - px(side / 2.0)), gpui_kit::size(px(side), px(side)));
        let glyph = Icon::Lock;
        window.paint_svg(b, glyph.path().into(), Some(glyph.svg_bytes()), TransformationMatrix::unit(), theme::hsla(label), cx).ok();
    }
}

/// A node's title band and body fills: the surface roles, tinted by its colour when it has one. A
/// bypassed node's title band takes the bypass label colour instead, so it reads apart from a muted one.
pub fn fills(node: &CanvasNode) -> (Hsla, Hsla) {
    let (mut title, mut body) = (tk::color(tk::canvas::NODE_TITLE_ROLE), tk::canvas::NODE_FILL);
    if let Some(n) = node.label {
        let c = tk::color(ColorRole::Label(n));
        (title, body) = (title.mix(c, tk::canvas::NODE_TINT_TITLE), body.mix(c, tk::canvas::NODE_TINT_BODY));
    }
    if node.bypassed {
        title = tk::color(tk::canvas::NODE_TITLE_ROLE).mix(tk::color(ColorRole::Label(tk::canvas::BYPASS_LABEL)), tk::canvas::BYPASS_TINT);
    }
    (theme::hsla(title), theme::hsla(body))
}

/// The border of a sticky note: a card's at rest.
pub fn border_ink() -> Hsla {
    theme::hsla(tk::canvas::NODE_BORDER_INK)
}

/// The width of a frame's border on screen: `NODE_BORDER` at the zoom, never under a hairline.
pub fn border_width(zoom: f32) -> Pixels {
    px((tk::canvas::NODE_BORDER * zoom).max(tk::size(Size::Hairline)))
}

/// The card body and title band (every painted level of detail starts with this; its border comes last,
/// `borders`). A collapsed node is all title band.
pub(super) fn card(window: &mut Window, r: Bounds<Pixels>, zoom: f32, node: &CanvasNode) {
    let radius = scaled(tk::canvas::NODE_RADIUS, zoom);
    let (title, body) = fills(node);
    window.paint_quad(rounded(r, radius, body, None));
    let band_h = scaled(title_band(), zoom);
    let low = if band_h >= r.size.height { radius } else { Pixels::ZERO };
    let band = Bounds::new(r.origin, size(r.size.width, band_h.min(r.size.height)));
    let corners = Corners { top_left: radius, top_right: radius, bottom_left: low, bottom_right: low };
    window.paint_quad(quad(band, corners, title, Edges::default(), transparent_black(), BorderStyle::Solid));
}

pub fn silhouette(window: &mut Window, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    card(window, vp.rect_to_screen(geo::node_bounds(node), canvas), vp.zoom, node);
}

/// The name of a node too far out to show anything else, at a size that reads, wrapped to the card.
pub fn silhouette_title(window: &mut Window, cx: &mut App, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    if f32::from(r.size.width) < tk::canvas::SILHOUETTE_TITLE_MIN_WIDTH {
        return;
    }
    let size = px(tk::canvas::SILHOUETTE_TITLE_PX);
    let (pad, line) = (px(tk::space(Space::Xxs)), size * 1.25);
    let room = r.size.width - pad * 2.0;
    let lines = (f32::from(r.size.height - pad) / f32::from(line)).floor().max(1.0) as usize;
    let role = tk::canvas::NODE_TITLE_TYPE;
    let ink = theme::color(ColorRole::Foreground);
    for (i, words) in wrap(window, &node.title, role, size, room, lines).into_iter().enumerate() {
        let at = point(r.origin.x + pad, r.origin.y + pad + line * (i as f32 + 0.5));
        text_fit(window, cx, &words, role, size, at, ink, false, Some(room));
    }
}

/// `s` broken at its spaces into at most `lines` lines of `room`; the last one holds all that is left.
fn wrap(window: &mut Window, s: &str, role: TypeRole, size: Pixels, room: Pixels, lines: usize) -> Vec<SharedString> {
    let mut out: Vec<String> = Vec::new();
    for word in s.split_whitespace() {
        let longer = out.last().map(|l| format!("{l} {word}"));
        let full = out.len() >= lines;
        match longer {
            Some(l) if full || shape(window, &l.clone().into(), role, size, black()).width <= room => *out.last_mut().expect("has a line") = l,
            _ => out.push(word.to_owned()),
        }
    }
    out.into_iter().map(SharedString::from).collect()
}

/// A node's drop shadow (an elevation token, stronger when selected), scaled with the zoom.
pub fn shadow(window: &mut Window, node: &CanvasNode, selected: bool, vp: &Viewport, canvas: Bounds<Pixels>) {
    let level = if selected { tk::Elevation::NodeSelected } else { tk::Elevation::Node };
    let Some(s) = tk::shadow(level) else { return };
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let radius = scaled(tk::canvas::NODE_RADIUS, vp.zoom);
    let shadow = BoxShadow {
        color: theme::hsla(s.color),
        offset: point(Pixels::ZERO, scaled(s.offset_y, vp.zoom)),
        blur_radius: scaled(s.blur, vp.zoom),
        spread_radius: Pixels::ZERO,
        inset: false,
    };
    window.paint_drop_shadows(r, Corners::all(radius), &[shadow]);
}

/// The mark of a node that warned when it last ran or whose model or file is not here, the lock of a locked node, or the plug of a node whose plugin is not installed, at the right end
/// of its title band (skipped when too small).
pub fn lock_glyph(window: &mut Window, cx: &mut App, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    let side = tk::size(Size::IconSmall) * vp.zoom;
    if side < tk::canvas::MIN_TEXT_PX {
        return;
    }
    let (glyph, role) = if node.warned() || node.lacks_file() {
        (Icon::Warning, ColorRole::Warn)
    } else if node.locked {
        (Icon::Lock, ColorRole::Muted)
    } else if node.unavailable() {
        (Icon::Plug, ColorRole::Muted)
    } else {
        return;
    };
    let c = vp.to_screen(geo::lock_center(node), canvas);
    let b = Bounds::new(point(c.x - px(side / 2.0), c.y - px(side / 2.0)), size(px(side), px(side)));
    window.paint_svg(b, glyph.path().into(), Some(glyph.svg_bytes()), TransformationMatrix::unit(), theme::color(role), cx).ok();
}

/// The sockets of one node: shape and colour from the socket palette, centred on the card edge with a
/// thin ring of the card fill so they read against the border, faded when optional and unconnected or
/// when a dragged wire cannot connect to them (`dim`), enlarged with a soft halo when hovered or
/// snapped to. A required input with no value or link gets a calm Error ring; `pulse` is the socket a
/// refused Run points at and how far its pulse has gone (0 to 1).
#[allow(clippy::too_many_arguments)]
pub fn sockets(window: &mut Window, graph: &CanvasGraph, ix: u32, vp: &Viewport, canvas: Bounds<Pixels>, hovered: Option<Socket>, dim: &std::collections::HashSet<Socket>, lit: &std::collections::HashSet<Socket>) {
    let node = &graph.nodes[ix as usize];
    let outputs = node.outputs.iter().enumerate().map(|(i, p)| (Side::Output, i, p, graph.output_used(ix, i as u16)));
    let inputs = node.inputs.iter().enumerate().filter(|(i, _)| geo::has_socket(node, *i)).map(|(i, r)| (Side::Input, i, &r.port, graph.input_link(ix, i as u16).is_some()));
    for (side, i, port, connected) in outputs.chain(inputs) {
        let here = Socket { node: ix, side, index: i as u16 };
        // The "+" row shows its socket only while a wire is over it.
        if port.adds().is_some() && hovered != Some(here) {
            continue;
        }
        let token = if hovered == Some(here) { Size::NodeSocketDotHover } else { Size::NodeSocketDot };
        let mut ink = tk::socket(port.role);
        if port.optional && !connected {
            ink = ink.with_alpha(tk::UNCONNECTED_OPTIONAL_OPACITY);
        }
        if dim.contains(&here) {
            ink = ink.with_alpha(ink.a * (1.0 - tk::DIM_OPACITY));
        }
        let c = vp.to_screen(geo::socket_anchor(node, side, i), canvas);
        let d = tk::size(token) * vp.zoom;
        if token == Size::NodeSocketDotHover {
            let h = d * socket::HALO;
            let halo = Bounds::new(point(c.x - px(h / 2.0), c.y - px(h / 2.0)), size(px(h), px(h)));
            window.paint_quad(rounded(halo, px(h / 2.0), theme::hsla(ink.with_alpha(ink.a * socket::HALO_ALPHA)), None));
        }
        if lit.contains(&here) {
            super::motion::lit_socket(window, c, d, ink);
        }
        let e = d * (1.0 + 2.0 * socket::EDGE_STROKE);
        let edge = Bounds::new(point(c.x - px(e / 2.0), c.y - px(e / 2.0)), size(px(e), px(e)));
        let edge_radius = if port.shape == SocketShape::Square { px(e * socket::SQUARE_RADIUS) } else { px(e / 2.0) };
        window.paint_quad(rounded(edge, edge_radius, theme::hsla(tk::canvas::NODE_FILL), None));
        dot(window, c, d, port.shape, theme::hsla(ink));
        let missing = side == Side::Input && !connected && node.inputs[i].missing;
        if missing {
            missing_ring(window, c, d, 1.0, socket::MISSING_ALPHA);
        }
    }
}

/// The ring around the socket a refused Run points at, `t` (0 to 1) into its time: each swell grows it and fades it out.
pub fn refused(window: &mut Window, graph: &CanvasGraph, at: Socket, t: f32, vp: &Viewport, canvas: Bounds<Pixels>) {
    let c = vp.to_screen(geo::socket_anchor(&graph.nodes[at.node as usize], at.side, at.index as usize), canvas);
    let phase = (t * socket::MISSING_PULSE_COUNT).fract();
    let grow = 1.0 + (socket::MISSING_PULSE_GROWTH - 1.0) * phase;
    missing_ring(window, c, tk::size(Size::NodeSocketDot) * vp.zoom, grow, socket::MISSING_ALPHA * (1.0 - phase));
}

/// A ring around a socket dot of diameter `d`, `grow` times the missing-ring size.
fn missing_ring(window: &mut Window, c: Point<Pixels>, d: f32, grow: f32, alpha: f32) {
    let ring = d * socket::MISSING_RING * grow;
    let r = Bounds::new(point(c.x - px(ring / 2.0), c.y - px(ring / 2.0)), size(px(ring), px(ring)));
    let ink = theme::hsla(tk::color(ColorRole::Error).with_alpha(alpha));
    let stroke = Edges::all(px(d * socket::MISSING_STROKE));
    window.paint_quad(quad(r, Corners::all(px(ring / 2.0)), transparent_black(), stroke, ink, BorderStyle::Solid));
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
            window.paint_quad(fill(notch, theme::hsla(tk::canvas::NODE_FILL)));
        }
    }
}

pub fn reroute(window: &mut Window, r: &Reroute, vp: &Viewport, canvas: Bounds<Pixels>) {
    let d = tk::size(Size::NodeRerouteDot) * vp.zoom;
    let c = vp.to_screen(r.pos, canvas);
    let b = Bounds::new(point(c.x - px(d / 2.0), c.y - px(d / 2.0)), size(px(d), px(d)));
    window.paint_quad(rounded(b, px(d / 2.0), theme::hsla(tk::socket(r.role)), Some(theme::color(ColorRole::Canvas))));
}

#[cfg(test)]
mod tests {
    use super::{runs, wrap};
    use gpui_kit::{HighlightStyle, TestAppContext, blue, px, red};

    #[test]
    fn a_marked_line_keeps_every_byte_and_colours_the_marks() {
        let mark = HighlightStyle { color: Some(blue()), ..HighlightStyle::default() };
        let of = |len, marks: &[_]| -> Vec<_> { runs(len, &gpui_kit::font("x"), red(), marks).iter().map(|r| (r.len, r.color == blue())).collect() };
        assert_eq!(of(20, &[(0..5, mark), (15..19, mark)]), [(5, true), (10, false), (4, true), (1, false)]);
        assert_eq!(of(4, &[(0..4, mark)]), [(4, true)]);
        assert_eq!(of(7, &[]), [(7, false)]);
    }

    #[gpui_kit::test]
    fn a_far_title_wraps_to_its_card_and_keeps_every_word(cx: &mut TestAppContext) {
        let cx = cx.add_empty_window();
        cx.update(|window, _| {
            let mut lines = |room, most| wrap(window, "Text Encode (SDXL) second", graft_tokens::canvas::NODE_TITLE_TYPE, px(10.5), px(room), most);
            assert_eq!(lines(1000.0, 3).len(), 1);
            let narrow = lines(20.0, 3);
            assert_eq!(narrow.len(), 3);
            assert_eq!(narrow.join(" "), "Text Encode (SDXL) second", "the last line holds the rest");
        });
    }
}

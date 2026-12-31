//! Painting the activity look over the canvas: the running node's pulsing glow (under its card),
//! the wash of a phase, the in-node progress bar and step text, the phase tag above a node's
//! top-right corner, and the preview image in the node's slot under its rows. Placed from token geometry through the
//! viewport, like the rest of the canvas.

use gpui_kit::*;
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Radius, Size};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::borders;
use super::geometry::{self as geo, title_band};
use super::model::CanvasNode;
use super::paint::{self, fills};
use super::runinfo::Visual;
use super::viewport::Viewport;
use crate::theme;

/// The time everything that moves goes by, so all of it keeps step.
pub fn clock() -> Duration {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed()
}

/// The glow's pulse, 0..1 over one period (a cosine: it rests at the low point and swells smoothly).
pub fn pulse() -> f32 {
    let t = clock().as_secs_f64() / act::PULSE_PERIOD.as_secs_f64();
    0.5 - 0.5 * (t.fract() as f32 * std::f32::consts::TAU).cos()
}

fn ink(phase: ActivityPhase) -> Hsla {
    theme::color(act::phase_role(phase))
}

fn radius(zoom: f32) -> Pixels {
    px(tk::canvas::NODE_RADIUS * zoom)
}

/// The running node's glow, painted before its card so the card sits on it.
pub fn glow(window: &mut Window, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>, pulse: f32) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let alpha = act::GLOW_ALPHA_LOW + (act::GLOW_ALPHA_HIGH - act::GLOW_ALPHA_LOW) * pulse;
    let shadow = BoxShadow {
        color: theme::hsla(tk::color(act::phase_role(ActivityPhase::Running)).with_alpha(alpha)),
        offset: point(Pixels::ZERO, Pixels::ZERO),
        blur_radius: px(act::GLOW_BLUR * vp.zoom),
        spread_radius: px(act::GLOW_SPREAD * vp.zoom),
        inset: false,
    };
    window.paint_drop_shadows(r, Corners::all(radius(vp.zoom)), &[shadow]);
}

fn text_width(window: &mut Window, s: &SharedString, role: tk::TypeRole, size: Pixels) -> Pixels {
    let f = tk::font(role);
    let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
    let run = TextRun { len: s.len(), font, color: transparent_black(), background_color: None, underline: None, strikethrough: None };
    window.text_system().shape_line(s.clone(), size, &[run], None).width
}

/// The wash, progress and header tag of a node's phase, painted over its card and under its border
/// (`borders`, which shows the phase too).
/// `moves`: `sweep` draws the bar of a node without a step count.
pub fn mark(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, moves: bool, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    header_tag(window, cx, node, v, r, vp);
    match v.phase {
        ActivityPhase::Running => progress(window, cx, node, v, moves, r, vp),
        ActivityPhase::Queued => wash(window, r, radius(vp.zoom)),
        // A waiting Pick keeps its candidates clear.
        ActivityPhase::Skipped if !v.waiting => wash(window, r, radius(vp.zoom)),
        _ => {}
    }
}

/// The canvas colour over a node that has not run (queued, skipped).
fn wash(window: &mut Window, r: Bounds<Pixels>, rad: Pixels) {
    window.paint_quad(quad(r, Corners::all(rad), theme::hsla(tk::color(ColorRole::Canvas).with_alpha(act::QUEUED_WASH)), Edges::default(), transparent_black(), BorderStyle::Solid));
}

/// The title band of a card at `r` and the height of the progress bar along its bottom.
fn band(r: Bounds<Pixels>, zoom: f32) -> (Pixels, Pixels) {
    let band = px(title_band() * zoom).min(r.size.height);
    (band, px((act::PROGRESS_HEIGHT * zoom).max(2.0)).min(band))
}

/// The progress bar of a card at `r` between two shares of its width. On a collapsed card it follows the rounded
/// bottom, inside the border.
fn bar(window: &mut Window, node: &CanvasNode, r: Bounds<Pixels>, zoom: f32, (from, to): (f32, f32), ink: Hsla) {
    let (band, h) = band(r, zoom);
    let (left, right) = (r.origin.x + r.size.width * from, r.origin.x + r.size.width * to);
    if !node.collapsed {
        let bottom = r.origin.y + band;
        return window.paint_quad(fill(Bounds::from_corners(point(left, bottom - h), point(right, bottom)), ink));
    }
    let h = h + borders::inside(window, ActivityPhase::Running, zoom);
    let part = Bounds::from_corners(point(left, r.origin.y), point(right, r.bottom()));
    window.with_content_mask(Some(ContentMask { bounds: part }), |window| {
        let edges = Edges { bottom: h, ..Edges::default() };
        window.paint_quad(quad(r, Corners::all(radius(zoom)), transparent_black(), edges, ink, BorderStyle::Solid));
    });
}

/// Whether the bar of a node sweeps: it runs without a step count.
pub fn sweeps(v: &Visual) -> bool {
    v.phase == ActivityPhase::Running && v.frac.is_none()
}

/// The short bar that sweeps with the pulse over the track of a node without a step count: it is busy.
pub fn sweep(window: &mut Window, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let from = (1.0 - act::PROGRESS_SWEEP) * pulse();
    bar(window, node, r, vp.zoom, (from, from + act::PROGRESS_SWEEP), ink(ActivityPhase::Running));
}

/// The bar along the bottom of the title band, from side to side of the card, and the step count at its
/// right end.
fn progress(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, moves: bool, r: Bounds<Pixels>, vp: &Viewport) {
    let (band, h) = band(r, vp.zoom);
    let accent = ink(ActivityPhase::Running);
    bar(window, node, r, vp.zoom, (0.0, 1.0), accent.opacity(act::PROGRESS_TRACK_ALPHA));
    match v.frac {
        Some(done) if done > 0.0 => bar(window, node, r, vp.zoom, (0.0, done.min(1.0)), accent),
        None if !moves => bar(window, node, r, vp.zoom, (0.0, 1.0), accent.opacity(act::PROGRESS_STILL_ALPHA)),
        _ => {}
    }
    // "12/28" over the category text.
    if v.frac.is_some() && vp.zoom >= act::TAG_TEXT_MIN_ZOOM {
        let text: SharedString = v.tag.clone();
        let font = theme::zoomed_font_px(tk::TypeRole::Value, vp.zoom);
        let pad = px(tk::space(tk::Space::S) * vp.zoom);
        let width = text_width(window, &text, tk::TypeRole::Value, font);
        if !beside_title(window, node, width + pad, r, vp) {
            return pill(window, cx, &text, accent, Seat::Edge, node, r, vp);
        }
        // The category sits in the same spot: cover all of it.
        let shown = super::header::fit(window, node, vp.zoom).category_width;
        let end = header_end(node, r, vp);
        let reach = px(shown * vp.zoom).max(width + pad);
        cover(window, node, Bounds::new(point(end - reach - pad / 2.0, r.origin.y), size(reach + pad / 2.0, band - h)));
        let at = point(end, r.origin.y + (band - h) / 2.0);
        paint::text(window, cx, &text, tk::TypeRole::Value, font, at, ink(ActivityPhase::Running), true);
    }
}

/// Where the header's category ends (screen px): the step count and the phase tag end there too, left
/// of the lock glyph and the info icon.
fn header_end(node: &CanvasNode, r: Bounds<Pixels>, vp: &Viewport) -> Pixels {
    r.origin.x + px((node.width - geo::header_tail(node)) * vp.zoom)
}

/// The header's own fill over `area` (above the header's hairline), so the category under a step count or a
/// tag does not show through. The card's border is painted after it.
fn cover(window: &mut Window, node: &CanvasNode, area: Bounds<Pixels>) {
    let hair = px(tk::size(Size::Hairline));
    let above = Bounds::new(area.origin, size(area.size.width, (area.size.height - hair).max(Pixels::ZERO)));
    window.paint_quad(fill(above, fills(node).0));
}

/// Far out, the phase as a coloured dot above the node's top-right corner (painted last, over every
/// node); closer in the tag sits in the header (`header_tag`, painted with the node).
pub fn tag_above(window: &mut Window, _cx: &mut App, node: &CanvasNode, v: &Visual, vp: &Viewport, canvas: Bounds<Pixels>) {
    if vp.zoom >= act::TAG_TEXT_MIN_ZOOM {
        return;
    }
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let dot = px((act::TAG_DOT * vp.zoom).max(5.0));
    // A coloured dot on the corner: the phase at a glance, however far out.
    let at = point(r.right() - dot, r.origin.y - dot * 1.4);
    window.paint_quad(quad(Bounds::new(at, size(dot, dot)), Corners::all(dot), ink(v.phase), Edges::default(), transparent_black(), BorderStyle::Solid));
}

/// The phase tag ("cached", "1.4 s", "failed", …) in the header, where the category ends: it covers the
/// category. A running node with a step count shows the count there instead (`progress`).
fn header_tag(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, r: Bounds<Pixels>, vp: &Viewport) {
    if vp.zoom < act::TAG_TEXT_MIN_ZOOM || (v.phase == ActivityPhase::Running && v.frac.is_some()) {
        return;
    }
    pill(window, cx, &v.tag, ink(v.phase), Seat::Header, node, r, vp);
}

/// Where a pill sits: in the header where the title leaves room, else on the card's top edge.
#[derive(Clone, Copy, PartialEq)]
enum Seat {
    Header,
    Edge,
}

/// Whether `width` at the header's right end leaves the title whole.
fn beside_title(window: &mut Window, node: &CanvasNode, width: Pixels, r: Bounds<Pixels>, vp: &Viewport) -> bool {
    let title = r.origin.x + px(super::header::title_end(window, node, vp.zoom) * vp.zoom);
    header_end(node, r, vp) - width >= title
}

fn pill_width(window: &mut Window, label: &SharedString, zoom: f32) -> Pixels {
    let (dot, pad) = (px((act::TAG_DOT * zoom).max(5.0)), px(act::TAG_PAD * zoom));
    text_width(window, label, act::TAG_TYPE, theme::zoomed_font_px(act::TAG_TYPE, zoom)) + pad * 2.5 + dot
}

/// Whether the tag stands in the header and not on the card's edge.
pub(super) fn tag_fits(window: &mut Window, node: &CanvasNode, label: &SharedString, r: Bounds<Pixels>, vp: &Viewport) -> bool {
    let width = pill_width(window, label, vp.zoom) + px(act::TAG_PAD * vp.zoom);
    beside_title(window, node, width, r, vp)
}

/// A dot and a word in a pill, at the header's right end. It never lies on the title: with too little room beside it, it
/// moves up onto the card's edge.
#[allow(clippy::too_many_arguments)]
fn pill(window: &mut Window, cx: &mut App, label: &SharedString, colour: Hsla, seat: Seat, node: &CanvasNode, r: Bounds<Pixels>, vp: &Viewport) {
    let dot = px((act::TAG_DOT * vp.zoom).max(5.0));
    let font = theme::zoomed_font_px(act::TAG_TYPE, vp.zoom);
    let height = px(act::TAG_HEIGHT * vp.zoom);
    let pad = px(act::TAG_PAD * vp.zoom);
    let width = pill_width(window, label, vp.zoom);
    let band = px(title_band() * vp.zoom).min(r.size.height);
    let end = header_end(node, r, vp);
    let inside = seat == Seat::Header && tag_fits(window, node, label, r, vp);
    let top = match inside {
        true => r.origin.y + (band - height) / 2.0,
        false => r.origin.y - height * act::TAG_OVER_EDGE,
    };
    let tag_r = Bounds::new(point(end - width, top), size(width, height));
    if inside {
        // The whole category goes under the cover, however much wider than the tag it is.
        let shown = px(super::header::fit(window, node, vp.zoom).category_width * vp.zoom).max(width);
        cover(window, node, Bounds::new(point(end - shown - pad, r.origin.y), size(shown + pad, band)));
    }
    let back = match inside {
        true => theme::hsla(tk::color(ColorRole::SurfaceSunken).with_alpha(act::TAG_BACKDROP)),
        false => theme::color(ColorRole::SurfaceSunken),
    };
    window.paint_quad(quad(tag_r, Corners::all(height / 2.0), back, Edges::all(px(tk::size(Size::Hairline))), colour, BorderStyle::Solid));
    let dot_at = point(tag_r.origin.x + pad, tag_r.origin.y + (height - dot) / 2.0);
    window.paint_quad(quad(Bounds::new(dot_at, size(dot, dot)), Corners::all(dot), colour, Edges::default(), transparent_black(), BorderStyle::Solid));
    paint::text(window, cx, label, act::TAG_TYPE, font, point(dot_at.x + dot + pad / 2.0, tag_r.origin.y + height / 2.0), colour, false);
}

/// The run preview in the node's own slot, under its rows (`geometry::preview_rect`): it follows the node's
/// width and is covered by nodes above it, like a Save image preview.
pub fn preview(window: &mut Window, v: &Visual, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>) {
    let (Some(p), Some(slot)) = (&v.preview, geo::preview_rect(node)) else { return };
    if vp.zoom < act::PREVIEW_MIN_ZOOM {
        return;
    }
    let area = vp.rect_to_screen(slot, canvas);
    let corners = Corners::all(px(tk::radius(Radius::Small) * vp.zoom));
    window.paint_quad(quad(area.dilate(px(tk::size(Size::Hairline))), corners, theme::color(ColorRole::SurfaceSunken), Edges::all(px(tk::size(Size::Hairline))), ink(v.phase).opacity(act::SETTLED_EDGE_ALPHA), BorderStyle::Solid));
    window.paint_image(area, area, corners, p.image.clone(), 0, false).ok();
}

/// The agent-edit glow, painted before the card (`strength` 1 fresh, fading to 0).
pub fn agent_glow(window: &mut Window, node: &CanvasNode, strength: f32, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let shadow = BoxShadow {
        color: theme::hsla(tk::color(act::AGENT_ROLE).with_alpha(act::AGENT_GLOW_ALPHA * strength)),
        offset: point(Pixels::ZERO, Pixels::ZERO),
        blur_radius: px(act::AGENT_GLOW_BLUR * vp.zoom),
        spread_radius: px(act::GLOW_SPREAD * vp.zoom),
        inset: false,
    };
    window.paint_drop_shadows(r, Corners::all(radius(vp.zoom)), &[shadow]);
}

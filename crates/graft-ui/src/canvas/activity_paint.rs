//! Painting the activity look over the canvas: the running node's pulsing glow (under its card),
//! the outline of each phase, the in-node progress bar and step text, the phase tag above a node's
//! top-right corner, and the preview image in the node's slot under its rows. Placed from token geometry through the
//! viewport, like the rest of the canvas.

use gpui_kit::*;
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Radius, Size};
use std::sync::OnceLock;
use std::time::Instant;

use super::decor::outline;
use super::geometry::{self as geo, title_band};
use super::model::CanvasNode;
use super::paint::{self, fills};
use super::runinfo::Visual;
use super::viewport::Viewport;
use crate::theme;

/// The glow's pulse, 0..1 over one period (a cosine: it rests at the low point and swells smoothly).
pub fn pulse() -> f32 {
    static START: OnceLock<Instant> = OnceLock::new();
    let t = START.get_or_init(Instant::now).elapsed().as_secs_f32() / act::PULSE_PERIOD.as_secs_f32();
    0.5 - 0.5 * (t.fract() * std::f32::consts::TAU).cos()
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

/// The outline, wash, progress and header tag of a node's phase, painted over its card.
pub fn mark(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let rad = radius(vp.zoom);
    header_tag(window, cx, node, v, r, vp);
    let edge = |design: f32| px((design * vp.zoom).max(1.0));
    match v.phase {
        ActivityPhase::Running => {
            outline(window, r, rad, edge(act::ACTIVE_EDGE), ink(v.phase));
            progress(window, cx, node, v, r, rad, vp);
        }
        ActivityPhase::Queued => {
            wash(window, r, rad);
            outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase));
        }
        ActivityPhase::Cached | ActivityPhase::Done => {
            outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase).opacity(act::SETTLED_EDGE_ALPHA));
        }
        // A failure stays compact: a thin settled outline, the title accent and the tag (the message
        // is in the hover card).
        ActivityPhase::Failed => outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase).opacity(act::SETTLED_EDGE_ALPHA)),
        // Stopped by the user: a full-strength Warn outline, not a failure's.
        ActivityPhase::Cancelled => outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase)),
        // Never ran: washed like a queued node, with a dashed outline (a waiting Pick keeps its candidates clear).
        ActivityPhase::Skipped => {
            if !v.waiting {
                wash(window, r, rad);
            }
            let e = edge(act::STATE_EDGE);
            window.paint_quad(quad(r.dilate(e / 2.0), Corners::all(rad + e / 2.0), transparent_black(), Edges::all(e), ink(v.phase), BorderStyle::Dashed));
        }
    }
}

/// The canvas colour over a node that has not run (queued, skipped).
fn wash(window: &mut Window, r: Bounds<Pixels>, rad: Pixels) {
    window.paint_quad(quad(r, Corners::all(rad), theme::hsla(tk::color(ColorRole::Canvas).with_alpha(act::QUEUED_WASH)), Edges::default(), transparent_black(), BorderStyle::Solid));
}

/// The bar along the bottom of the title band and the step count at its right end.
fn progress(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, r: Bounds<Pixels>, rad: Pixels, vp: &Viewport) {
    let band = px(title_band() * vp.zoom).min(r.size.height);
    let h = px((act::PROGRESS_HEIGHT * vp.zoom).max(2.0)).min(band);
    let track = Bounds::new(point(r.origin.x + rad / 2.0, r.origin.y + band - h), size(r.size.width - rad, h));
    let accent = ink(ActivityPhase::Running);
    window.paint_quad(fill(track, accent.opacity(act::PROGRESS_TRACK_ALPHA)));
    let frac = v.frac.unwrap_or(0.0);
    if frac > 0.0 {
        window.paint_quad(fill(Bounds::new(track.origin, size(track.size.width * frac, h)), accent));
    } else if v.frac.is_none() {
        // No step count: a short bar that sweeps with the pulse tells the node is busy.
        let w = track.size.width * 0.25;
        let x = track.origin.x + (track.size.width - w) * pulse();
        window.paint_quad(fill(Bounds::new(point(x, track.origin.y), size(w, h)), accent));
    }
    // "12/28" over the category text.
    if v.frac.is_some() && vp.zoom >= act::TAG_TEXT_MIN_ZOOM {
        let text: SharedString = v.tag.clone();
        let font = theme::zoomed_font_px(tk::TypeRole::Value, vp.zoom);
        let pad = px(tk::space(tk::Space::S) * vp.zoom);
        let width = text_width(window, &text, tk::TypeRole::Value, font);
        // The category sits in the same spot: cover all of it.
        let shown = super::header::fit(window, node).category_width;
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

/// The header's own fill over `area` (inside the card's border and the header's hairline), so the
/// category under a step count or a tag does not show through.
fn cover(window: &mut Window, node: &CanvasNode, area: Bounds<Pixels>) {
    let hair = px(tk::size(Size::Hairline));
    let inner = Bounds::new(point(area.origin.x, area.origin.y + hair), size(area.size.width, (area.size.height - hair * 2.0).max(Pixels::ZERO)));
    window.paint_quad(fill(inner, fills(node).0));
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
    let colour = ink(v.phase);
    let dot = px((act::TAG_DOT * vp.zoom).max(5.0));
    let label: SharedString = v.tag.clone();
    let font = theme::zoomed_font_px(act::TAG_TYPE, vp.zoom);
    let height = px(act::TAG_HEIGHT * vp.zoom);
    let pad = px(act::TAG_PAD * vp.zoom);
    let width = text_width(window, &label, act::TAG_TYPE, font) + pad * 2.0 + dot + pad / 2.0;
    let band = px(title_band() * vp.zoom).min(r.size.height);
    let end = header_end(node, r, vp);
    let tag_r = Bounds::new(point(end - width, r.origin.y + (band - height) / 2.0), size(width, height));
    // The whole category goes under the cover, however much wider than the tag it is.
    let shown = px(super::header::fit(window, node).category_width * vp.zoom).max(width);
    cover(window, node, Bounds::new(point(end - shown - pad, r.origin.y), size(shown + pad, band)));
    let back = theme::hsla(tk::color(ColorRole::SurfaceSunken).with_alpha(act::TAG_BACKDROP));
    window.paint_quad(quad(tag_r, Corners::all(height / 2.0), back, Edges::all(px(tk::size(Size::Hairline))), colour, BorderStyle::Solid));
    let dot_at = point(tag_r.origin.x + pad, tag_r.origin.y + (height - dot) / 2.0);
    window.paint_quad(quad(Bounds::new(dot_at, size(dot, dot)), Corners::all(dot), colour, Edges::default(), transparent_black(), BorderStyle::Solid));
    paint::text(window, cx, &label, act::TAG_TYPE, font, point(dot_at.x + dot + pad / 2.0, tag_r.origin.y + height / 2.0), colour, false);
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

/// The agent-edit outline over the card.
pub fn agent_outline(window: &mut Window, node: &CanvasNode, strength: f32, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    outline(window, r, radius(vp.zoom), px((act::AGENT_EDGE * vp.zoom).max(1.0)), theme::color(act::AGENT_ROLE).opacity(strength.clamp(0.0, 1.0)));
}

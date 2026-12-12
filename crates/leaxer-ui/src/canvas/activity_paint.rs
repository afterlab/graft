//! Painting the activity look over the canvas: the running node's pulsing glow (under its card),
//! the outline of each phase, the in-node progress bar and step text, the phase tag above a node's
//! top-right corner, and the preview image hanging below it. Placed from token geometry through the
//! viewport, like the rest of the canvas.

use gpui_kit::*;
use leaxer_tokens::activity::{self as act, ActivityPhase};
use leaxer_tokens::{self as tk, ColorRole, Radius, Size};
use std::sync::OnceLock;
use std::time::Instant;

use super::decor::outline;
use super::geometry::{self as geo, title_band};
use super::model::CanvasNode;
use super::paint::{self, fills};
use super::runinfo::Visual;
use super::viewport::{Lod, Viewport};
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
    px(tk::radius(Radius::Medium) * zoom)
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

/// The outline, wash and progress of a node's phase, painted over its card.
pub fn mark(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, vp: &Viewport, canvas: Bounds<Pixels>) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let rad = radius(vp.zoom);
    let edge = |design: f32| px((design * vp.zoom).max(1.0));
    match v.phase {
        ActivityPhase::Running => {
            outline(window, r, rad, edge(act::ACTIVE_EDGE), ink(v.phase));
            progress(window, cx, node, v, r, rad, vp);
        }
        ActivityPhase::Queued => {
            window.paint_quad(quad(r, Corners::all(rad), theme::hsla(tk::color(ColorRole::Canvas).with_alpha(act::QUEUED_WASH)), Edges::default(), transparent_black(), BorderStyle::Solid));
            outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase));
        }
        ActivityPhase::Cached | ActivityPhase::Done => {
            outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase).opacity(act::SETTLED_EDGE_ALPHA));
        }
        // A failure stays compact: a thin settled outline, the title accent and the tag (the message
        // is in the hover card).
        ActivityPhase::Failed => outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase).opacity(act::SETTLED_EDGE_ALPHA)),
        ActivityPhase::Skipped => outline(window, r, rad, edge(act::STATE_EDGE), ink(v.phase).opacity(act::SETTLED_EDGE_ALPHA)),
    }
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
        // The category sits in the same spot (at most CATEGORY_SHARE of the card): cover all of it.
        let reach = px(node.width * tk::canvas::CATEGORY_SHARE * vp.zoom).max(width + pad * 2.0);
        let cover = Bounds::new(point(r.right() - reach - pad, r.origin.y + rad / 3.0), size(reach + pad - rad / 3.0, band - h - rad / 3.0));
        window.paint_quad(fill(cover, fills(node.label).0));
        let at = point(r.right() - pad, r.origin.y + (band - h) / 2.0);
        paint::text(window, cx, &text, tk::TypeRole::Value, font, at, ink(ActivityPhase::Running), true);
    }
}

/// The tag above the node's top-right corner and the preview beside it (painted last, over every node).
/// `blocked` says whether a graph-space rectangle overlaps another node.
pub fn tag_and_preview(window: &mut Window, cx: &mut App, node: &CanvasNode, v: &Visual, vp: &Viewport, canvas: Bounds<Pixels>, lod: Lod, blocked: &dyn Fn(Bounds<f32>) -> bool) {
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    tag(window, cx, v, r, vp);
    if lod != Lod::Silhouette && vp.zoom >= act::PREVIEW_MIN_ZOOM {
        preview(window, v, node, vp, canvas, blocked);
    }
}

fn tag(window: &mut Window, cx: &mut App, v: &Visual, r: Bounds<Pixels>, vp: &Viewport) {
    let colour = ink(v.phase);
    let dot = px((act::TAG_DOT * vp.zoom).max(5.0));
    if vp.zoom < act::TAG_TEXT_MIN_ZOOM {
        // A coloured dot on the corner: the phase at a glance, however far out.
        let at = point(r.right() - dot, r.origin.y - dot * 1.4);
        window.paint_quad(quad(Bounds::new(at, size(dot, dot)), Corners::all(dot), colour, Edges::default(), transparent_black(), BorderStyle::Solid));
        return;
    }
    let label: SharedString = match (v.phase, v.frac) {
        (ActivityPhase::Running, Some(f)) => format!("{:.0} %", f * 100.0).into(),
        _ => v.tag.clone(),
    };
    let font = theme::zoomed_font_px(act::TAG_TYPE, vp.zoom);
    let height = px(act::TAG_HEIGHT * vp.zoom);
    let pad = px(act::TAG_PAD * vp.zoom);
    let width = text_width(window, &label, act::TAG_TYPE, font) + pad * 2.0 + dot + pad / 2.0;
    let gap = px(act::TAG_GAP * vp.zoom);
    let tag_r = Bounds::new(point(r.right() - width, r.origin.y - gap - height), size(width, height));
    let back = theme::hsla(tk::color(ColorRole::SurfaceSunken).with_alpha(act::TAG_BACKDROP));
    window.paint_quad(quad(tag_r, Corners::all(height / 2.0), back, Edges::all(px(tk::size(Size::Hairline))), colour, BorderStyle::Solid));
    let dot_at = point(tag_r.origin.x + pad, tag_r.origin.y + (height - dot) / 2.0);
    window.paint_quad(quad(Bounds::new(dot_at, size(dot, dot)), Corners::all(dot), colour, Edges::default(), transparent_black(), BorderStyle::Solid));
    paint::text(window, cx, &label, act::TAG_TYPE, font, point(dot_at.x + dot + pad / 2.0, tag_r.origin.y + height / 2.0), colour, false);
}

/// Where a preview of `size` (graph units) goes: the first of below, right, left and above the node
/// where it covers no other node; below when every place is taken (it is painted over its
/// neighbours then, as the run's newest information).
pub fn preview_rect(node: Bounds<f32>, size: Size2, blocked: &dyn Fn(Bounds<f32>) -> bool) -> Bounds<f32> {
    let gap = act::PREVIEW_GAP;
    let tag_room = act::TAG_HEIGHT + act::TAG_GAP;
    let at = |x: f32, y: f32| Bounds::new(point(x, y), gpui_kit::size(size.0, size.1));
    let (o, s) = (node.origin, node.size);
    let below = at(o.x, o.y + s.height + gap);
    [below, at(o.x + s.width + gap, o.y), at(o.x - gap - size.0, o.y), at(o.x, o.y - tag_room - gap - size.1)]
        .into_iter()
        .find(|r| !blocked(*r))
        .unwrap_or(below)
}

/// A preview's width and height in graph units.
pub type Size2 = (f32, f32);

fn preview(window: &mut Window, v: &Visual, node: &CanvasNode, vp: &Viewport, canvas: Bounds<Pixels>, blocked: &dyn Fn(Bounds<f32>) -> bool) {
    let Some(p) = &v.preview else { return };
    let nb = geo::node_bounds(node);
    let scale = (act::PREVIEW_MAX / p.width as f32).min(act::PREVIEW_MAX / p.height as f32).min((nb.size.width / p.width as f32).max(0.0));
    let place = preview_rect(nb, (p.width as f32 * scale, p.height as f32 * scale), blocked);
    let area = vp.rect_to_screen(place, canvas);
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

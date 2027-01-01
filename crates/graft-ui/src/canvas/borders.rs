//! The border of a card. Everything that fills a part of a card (the header, a wash, the progress bar, the
//! cover under a phase tag, a lit row) is painted before it, and the card has only this one: at rest a
//! hairline, after or during a run the colour of the phase, selected the selection colour. A running card
//! keeps its outline when it is selected and wears the selection as a ring around it.
//!
//! Everything is placed on whole device pixels, so all four sides come out equally thick at every zoom and
//! display scale.

use gpui_kit::*;
use graft_tokens::activity::{self as act, ActivityPhase};
use graft_tokens::{self as tk, ColorRole, Rgba, Size};

use super::geometry as geo;
use super::layers::Scene;
use super::model::CanvasNode;
use super::viewport::{Lod, Viewport};
use crate::theme;

/// What decides how a card's border looks.
#[derive(Clone, Copy, Default)]
pub struct Marks {
    pub hovered: bool,
    pub selected: bool,
    pub phase: Option<ActivityPhase>,
    /// How visible the mark of an agent's edit still is (1 fresh, 0 gone).
    pub agent: Option<f32>,
}

impl Marks {
    /// The marks of card `ix` as every layer sees them.
    pub fn of(node: &CanvasNode, ix: u32, scene: &Scene, hovered: Option<u32>, agent: Option<f32>) -> Self {
        Self {
            hovered: hovered == Some(ix),
            selected: scene.decor.selection.nodes.contains(&ix),
            phase: scene.activity.nodes.get(&ix).map(|v| v.phase).or(node.failed().then_some(ActivityPhase::Failed)),
            agent,
        }
    }
}

/// One line around a card: its width, how much of it lies outside the card's edge (device px), its colour.
#[derive(Clone, Copy)]
struct Line {
    width: f32,
    outside: f32,
    ink: Rgba,
}

/// `design` graph units as whole device pixels, at least one.
fn device(design: f32, zoom: f32, scale: f32) -> f32 {
    ((design * zoom).max(tk::size(Size::Hairline)) * scale).round().max(1.0)
}

/// The line a run leaves around a card.
fn phase_line(phase: ActivityPhase, zoom: f32, scale: f32) -> Line {
    let edge = if phase == ActivityPhase::Running { act::ACTIVE_EDGE } else { act::STATE_EDGE };
    let width = device(edge, zoom, scale);
    let strength = if matches!(phase, ActivityPhase::Cached | ActivityPhase::Done) { act::SETTLED_EDGE_ALPHA } else { 1.0 };
    // Mixed, not see-through: what lies under the border (the canvas outside, the card inside) must not show
    // as two tones.
    let ink = tk::color(ColorRole::Canvas).mix(tk::color(act::phase_role(phase)), strength);
    Line { width, outside: (width / 2.0).floor(), ink }
}

/// The card's line without a selection.
fn line(node: &CanvasNode, marks: &Marks, lod: Lod, zoom: f32, scale: f32) -> Option<Line> {
    let rest = || {
        let ink = if marks.hovered { tk::canvas::NODE_BORDER_HOVER } else { tk::canvas::NODE_BORDER_INK };
        let dim = if node.dimmed { tk::DIM_OPACITY } else { 0.0 };
        Line { width: device(tk::canvas::NODE_BORDER, zoom, scale), outside: 0.0, ink: ink.mix(tk::color(ColorRole::Canvas), dim) }
    };
    let base = match marks.phase.filter(|p| *p != ActivityPhase::Queued) {
        // A node that waits looks like any other: its tag says that it is queued.
        Some(phase) => Some(phase_line(phase, zoom, scale)),
        // Far out a card at rest is a plain block.
        None => (lod != Lod::Silhouette).then(rest),
    };
    let Some(strength) = marks.agent.filter(|s| *s > 0.0 && marks.phase != Some(ActivityPhase::Running)) else { return base };
    // The mark of an edit fades into the border the card has anyway.
    let under = base.unwrap_or_else(rest);
    let strength = strength.min(1.0);
    let toward = |from: f32, to: f32| (from + (to - from) * strength).round();
    let width = device(act::AGENT_EDGE, zoom, scale);
    Some(Line { width: toward(under.width, width).max(1.0), outside: toward(under.outside, (width / 2.0).floor()), ink: under.ink.mix(tk::color(act::AGENT_ROLE), strength) })
}

/// The border of `node`, over everything the card painted and under its sockets.
pub fn paint(window: &mut Window, node: &CanvasNode, marks: Marks, vp: &Viewport, canvas: Bounds<Pixels>) {
    let scale = window.scale_factor();
    // Corner by corner, as the fills are placed: the size rounded by itself can miss them by a pixel.
    let r = vp.rect_to_screen(geo::node_bounds(node), canvas);
    let card = Bounds::from_corners(window.pixel_snap_point(r.origin), window.pixel_snap_point(r.bottom_right()));
    let radius = tk::canvas::NODE_RADIUS * vp.zoom * scale;
    let mut draw = |width: f32, outside: f32, ink: Rgba| {
        let r = card.dilate(px(outside / scale));
        let corners = Corners::all(px((radius + outside) / scale));
        window.paint_quad(quad(r, corners, transparent_black(), Edges::all(px(width / scale)), theme::hsla(ink), BorderStyle::Solid));
    };
    let selection = (tk::size(Size::SelectionEdge) * scale).round().max(1.0);
    let accent = tk::color(ColorRole::Accent);
    let running = marks.phase == Some(ActivityPhase::Running);
    if marks.selected && !running {
        return draw(selection, 0.0, accent);
    }
    let Some(line) = line(node, &marks, Lod::for_zoom(vp.zoom), vp.zoom, scale) else { return };
    if marks.selected {
        // The canvas between the two keeps them apart: both are shades of the accent.
        let gap = (act::SELECTED_GAP * scale).round().max(1.0);
        draw(gap + 1.0, line.outside + gap, tk::color(ColorRole::Canvas));
        draw(selection, line.outside + gap + selection, accent);
    }
    draw(line.width, line.outside, line.ink);
}

/// How far the border of `node` reaches into the card (screen px): what is painted there must clear it.
pub fn inside(window: &Window, phase: ActivityPhase, zoom: f32) -> Pixels {
    let scale = window.scale_factor();
    let line = phase_line(phase, zoom, scale);
    px((line.width - line.outside) / scale)
}

#[cfg(test)]
mod tests {
    use super::{ActivityPhase, CanvasNode, Lod, Marks, line};

    /// A node that waits wears the border of a node at rest.
    #[test]
    fn a_waiting_node_does_not_stand_out() {
        let node = CanvasNode::default();
        let of = |phase| line(&node, &Marks { phase, ..Marks::default() }, Lod::Full, 1.0, 1.0).map(|l| (l.width, l.outside, l.ink));
        assert_eq!(of(Some(ActivityPhase::Queued)), of(None));
        assert_ne!(of(Some(ActivityPhase::Done)), of(None));
    }
}

//! The frame-time overlay: frame interval (the whole window's cadence while the view moves), the
//! canvas's own CPU time (prepaint + paint of the canvas element, cards included) and what was
//! drawn. `--frame-log` prints the same readings to stdout once a second.

use gpui_kit::*;
use graft_tokens::{self as tk, ColorRole, Radius, Space, TypeRole};
use std::collections::VecDeque;
use std::time::Instant;

use super::viewport::Lod;
use crate::theme;

/// What one frame drew.
#[derive(Clone, Copy, Debug, Default)]
pub struct Counts {
    pub nodes: usize,
    pub nodes_total: usize,
    pub cards: usize,
    pub wires: usize,
    pub wires_total: usize,
}

pub struct FrameStats {
    last_frame: Option<Instant>,
    intervals: VecDeque<f32>,
    work: VecDeque<f32>,
    last_log: Instant,
    pub counts: Counts,
    pub zoom: f32,
    pub lod: Option<Lod>,
    pub widgets: &'static str,
    /// Widget entities alive in the cache, and how many were evicted so far.
    pub entities: (usize, u64),
}

impl FrameStats {
    /// `widgets`: the control set the cards use (for the readings).
    pub fn new(widgets: &'static str) -> Self {
        Self {
            last_frame: None,
            intervals: VecDeque::new(),
            work: VecDeque::new(),
            last_log: Instant::now(),
            counts: Counts::default(),
            zoom: 1.0,
            lod: None,
            widgets,
            entities: (0, 0),
        }
    }
}

fn push(q: &mut VecDeque<f32>, v: f32) {
    if q.len() == tk::canvas::FRAME_STATS_WINDOW {
        q.pop_front();
    }
    q.push_back(v);
}

fn avg_max(q: &VecDeque<f32>) -> (f32, f32) {
    if q.is_empty() {
        return (0.0, 0.0);
    }
    (q.iter().sum::<f32>() / q.len() as f32, q.iter().copied().fold(0.0, f32::max))
}

impl FrameStats {
    /// Record one painted frame: `started` is when the canvas began its prepaint.
    pub fn record(&mut self, started: Instant) {
        let now = Instant::now();
        push(&mut self.work, (now - started).as_secs_f32() * 1000.0);
        if let Some(prev) = self.last_frame {
            let gap = started - prev;
            if gap < tk::timing::FRAME_IDLE_GAP {
                push(&mut self.intervals, gap.as_secs_f32() * 1000.0);
            }
        }
        self.last_frame = Some(started);
    }

    pub fn lines(&self) -> [String; 4] {
        let (iv, im) = avg_max(&self.intervals);
        let fps = if iv > 0.0 { 1000.0 / iv } else { 0.0 };
        let (wv, wm) = avg_max(&self.work);
        let c = self.counts;
        let lod = self.lod.map_or("-", Lod::name);
        [
            format!("frame   {iv:5.1} ms avg  {im:5.1} max  {fps:4.0} fps"),
            format!("canvas  {wv:5.1} ms avg  {wm:5.1} max  (build + layout + paint)"),
            format!("nodes {}/{}  cards {}  wires {}/{}", c.nodes, c.nodes_total, c.cards, c.wires, c.wires_total),
            format!("zoom {:.2}  lod {lod}  widgets {}  entities {} ({} evicted)", self.zoom, self.widgets, self.entities.0, self.entities.1),
        ]
    }

    /// Print the readings once per log interval.
    pub fn maybe_log(&mut self) {
        if self.last_log.elapsed() < tk::timing::FRAME_LOG_INTERVAL {
            return;
        }
        self.last_log = Instant::now();
        let (iv, im) = avg_max(&self.intervals);
        let (wv, wm) = avg_max(&self.work);
        let c = self.counts;
        let (made, dropped) = super::runinfo::atlas_counts();
        println!(
            "frame-stats zoom={:.2} lod={} frame_avg_ms={iv:.2} frame_max_ms={im:.2} fps={:.0} canvas_avg_ms={wv:.2} canvas_max_ms={wm:.2} nodes={}/{} cards={} wires={}/{} entities={} evicted={} previews_made={made} previews_dropped={dropped} previews_in_atlas={}",
            self.zoom,
            self.lod.map_or("-", Lod::name),
            if iv > 0.0 { 1000.0 / iv } else { 0.0 },
            c.nodes,
            c.nodes_total,
            c.cards,
            c.wires,
            c.wires_total,
            self.entities.0,
            self.entities.1,
            made.saturating_sub(dropped)
        );
    }

    /// Paint the overlay in the canvas's top-right corner (screen-sized, never zoomed).
    pub fn paint(&self, window: &mut Window, cx: &mut App, canvas: Bounds<Pixels>) {
        let f = tk::font(TypeRole::Value);
        let font = Font { weight: FontWeight(f32::from(f.weight)), ..gpui_kit::font(f.family) };
        let pad = px(tk::space(Space::S));
        let line_height = px(f.line_height);
        let shaped: Vec<(ShapedLine, ColorRole)> = self
            .lines()
            .into_iter()
            .enumerate()
            .map(|(i, text)| {
                let ink = if i == 0 { ColorRole::Foreground } else { ColorRole::Muted };
                let run = TextRun { len: text.len(), font: font.clone(), color: theme::color(ink), background_color: None, underline: None, strikethrough: None };
                (window.text_system().shape_line(text.into(), px(f.size), &[run], None), ink)
            })
            .collect();
        let width = shaped.iter().map(|(l, _)| l.width).fold(Pixels::ZERO, Pixels::max) + pad * 2.0;
        let height = line_height * shaped.len() as f32 + pad * 2.0;
        let origin = point(canvas.right() - width - pad, canvas.origin.y + pad);
        let ink = tk::color(ColorRole::SurfaceSunken).with_alpha(tk::canvas::OVERLAY_OPACITY);
        window.paint_quad(quad(
            Bounds::new(origin, size(width, height)),
            Corners::all(theme::px_radius(Radius::Small)),
            theme::hsla(ink),
            Edges::all(px(tk::size(tk::Size::Hairline))),
            theme::color(ColorRole::Border),
            BorderStyle::Solid,
        ));
        for (i, (line, _)) in shaped.iter().enumerate() {
            let at = point(origin.x + pad, origin.y + pad + line_height * i as f32);
            line.paint(at, line_height, TextAlign::Left, None, window, cx).ok();
        }
    }
}

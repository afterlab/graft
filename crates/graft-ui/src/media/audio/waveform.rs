//! The waveform element: one column per device pixel over the visible range, drawn from the summary
//! pyramid with tokens only. Each column shows the peak range dimmed and the RMS range at full
//! strength; the played part is accent coloured, the rest faint. Lanes stack (an A/B compare draws the
//! side that is not playing faint); over them go the beat grid, the selected region with its two
//! edges, and the cursor line at the playback position.

use std::sync::Arc;

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    pcm::Pcm,
    summary::{Peak, Summary},
};
use crate::media::widgets::ScrubBounds;
use crate::theme;

/// Most columns drawn.
const MAX_COLUMNS: usize = 4096;

/// One stacked waveform.
#[derive(Clone)]
pub struct Lane {
    pub summary: Option<Arc<Summary>>,
    pub pcm: Option<Arc<Pcm>>,
    /// Drawn at full strength (false: the A/B side that is not playing).
    pub strong: bool,
}

/// What the element draws: the lanes over the visible seconds `view`, the cursor, the region and
/// the beat grid (seconds per beat). `waves`: false when the spectrogram is drawn under it.
#[derive(Clone)]
pub struct WaveView {
    pub lanes: Vec<Lane>,
    pub view: (f64, f64),
    pub cursor: f64,
    pub region: Option<(f64, f64)>,
    pub beat: Option<f64>,
    pub waves: bool,
}

impl WaveView {
    /// Horizontal position of time `t` as 0..1 of the width (outside the view: beyond 0..1).
    pub fn x_of(&self, t: f64) -> f32 {
        ((t - self.view.0) / (self.view.1 - self.view.0).max(f64::EPSILON)) as f32
    }
}

/// A waveform filling its parent; `bounds` receives the painted bounds for pointer maths.
pub fn waveform(view: WaveView, bounds: ScrubBounds) -> Div {
    div().relative().size_full().overflow_hidden().child(
        canvas(
            move |b, _, _| bounds.set(b),
            move |b, (), window, _| paint(b, &view, window),
        )
        .absolute()
        .size_full(),
    )
}

fn rect(x: f32, y0: f32, w: f32, y1: f32) -> Bounds<Pixels> {
    Bounds::new(point(px(x), px(y0)), gpui_kit::size(px(w), px(y1 - y0)))
}

fn paint(bounds: Bounds<Pixels>, view: &WaveView, window: &mut Window) {
    let hairline = 1.0 / window.scale_factor();
    let (width, height) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    if width < hairline || height < hairline {
        return;
    }
    let (left, top) = (f32::from(bounds.origin.x), f32::from(bounds.origin.y));
    let columns = ((width * window.scale_factor()).round() as usize).clamp(1, MAX_COLUMNS);
    let step = width / columns as f32;
    let span = (view.view.1 - view.view.0).max(f64::EPSILON);
    if let Some((a, b)) = view.region {
        let (x0, x1) = (view.x_of(a).clamp(0.0, 1.0), view.x_of(b).clamp(0.0, 1.0));
        if x1 > x0 {
            window.paint_quad(fill(
                rect(left + x0 * width, top, (x1 - x0) * width, top + height),
                theme::color(tk::ColorRole::Accent).opacity(tk::MARQUEE_FILL_OPACITY),
            ));
        }
    }
    if let Some(beat) = view.beat.filter(|b| *b > 0.0) {
        // Only while beats are at least a drag threshold apart; every fourth (a bar in 4/4) brighter.
        let gap = beat / span * f64::from(width);
        if gap >= f64::from(tk::size(tk::Size::DragThreshold)) {
            let first = (view.view.0 / beat).ceil() as i64;
            let last = (view.view.1 / beat).floor() as i64;
            for n in first..=last {
                let x = left + view.x_of(n as f64 * beat) * width;
                let role = if n % 4 == 0 {
                    tk::ColorRole::BorderActive
                } else {
                    tk::ColorRole::Border
                };
                window.paint_quad(fill(
                    rect(x, top, hairline, top + height),
                    theme::color(role),
                ));
            }
        }
    }
    let lanes = view.lanes.len().max(1);
    let lane_h = height / lanes as f32;
    for (n, lane) in view.lanes.iter().enumerate() {
        let lane_top = top + n as f32 * lane_h;
        let mid = lane_top + lane_h / 2.0;
        window.paint_quad(fill(
            rect(left, mid - hairline / 2.0, width, mid + hairline / 2.0),
            theme::color(tk::ColorRole::Border),
        ));
        if n > 0 {
            window.paint_quad(fill(
                rect(left, lane_top, width, lane_top + hairline),
                theme::color(tk::ColorRole::Border),
            ));
        }
        let (Some(summary), true) = (lane.summary.as_ref(), view.waves) else {
            continue;
        };
        let rate = lane.pcm.as_ref().map_or(0.0, |p| f64::from(p.rate));
        if rate <= 0.0 {
            continue;
        }
        let frames = (view.view.0 * rate)..(view.view.1 * rate);
        let half = lane_h / 2.0;
        let (done, rest) = if lane.strong {
            (
                theme::color(tk::ColorRole::Accent),
                theme::color(tk::ColorRole::Faint),
            )
        } else {
            (
                theme::color(tk::ColorRole::Faint),
                theme::color(tk::ColorRole::Border),
            )
        };
        let played = view.x_of(view.cursor);
        for (i, Peak { min, max, rms }) in summary
            .peaks(frames, columns, lane.pcm.as_deref())
            .into_iter()
            .enumerate()
        {
            let x = left + i as f32 * step;
            let ink = if (i as f32 + 0.5) / columns as f32 <= played {
                done
            } else {
                rest
            };
            let (hi, lo) = (
                (mid - max.clamp(-1.0, 1.0) * half).min(mid - hairline / 2.0),
                (mid - min.clamp(-1.0, 1.0) * half).max(mid + hairline / 2.0),
            );
            window.paint_quad(fill(rect(x, hi, step, lo), ink.opacity(tk::DIM_OPACITY)));
            let body = rms.min(1.0) * half;
            window.paint_quad(fill(
                rect(
                    x,
                    (mid - body).min(mid - hairline / 2.0),
                    step,
                    (mid + body).max(mid + hairline / 2.0),
                ),
                ink,
            ));
        }
    }
    if let Some((a, b)) = view.region {
        let edge = hairline
            .max(tk::size(tk::Size::SelectionEdge) / tk::REM_PX * f32::from(window.rem_size()));
        for t in [a, b] {
            let x = view.x_of(t);
            if (0.0..=1.0).contains(&x) {
                window.paint_quad(fill(
                    rect(left + x * width - edge / 2.0, top, edge, top + height),
                    theme::color(tk::ColorRole::Accent),
                ));
            }
        }
    }
    let x = view.x_of(view.cursor);
    if (0.0..=1.0).contains(&x) {
        let line = hairline.max(step);
        window.paint_quad(fill(
            rect(left + x * width - line / 2.0, top, line, top + height),
            theme::color(tk::ColorRole::Foreground),
        ));
    }
}

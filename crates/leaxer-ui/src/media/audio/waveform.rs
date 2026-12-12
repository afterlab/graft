//! The waveform element: one column per device pixel, drawn from the summary with tokens only. Each
//! column shows the peak range dimmed and the RMS range at full strength; the played part is accent
//! coloured, the rest faint, and a cursor line marks the playback position.

use std::sync::Arc;

use gpui_kit::*;
use leaxer_tokens as tk;

use super::summary::{Peak, Summary};
use crate::media::widgets::ScrubBounds;
use crate::theme;

/// Most columns drawn: the summary has at most this many distinct cells anyway.
const MAX_COLUMNS: usize = 4096;

/// A waveform filling its parent. `played` is the cursor position as 0..1; `bounds` receives the
/// painted bounds for pointer-to-position maths. Without a summary only the centre line shows.
pub fn waveform(summary: Option<Arc<Summary>>, played: f32, bounds: ScrubBounds) -> Div {
    div().relative().size_full().overflow_hidden().child(
        canvas(
            move |b, _, _| bounds.set(b),
            move |b, (), window, _| paint(b, summary.as_deref(), played, window),
        )
        .absolute()
        .size_full(),
    )
}

fn paint(bounds: Bounds<Pixels>, summary: Option<&Summary>, played: f32, window: &mut Window) {
    let hairline = 1.0 / window.scale_factor();
    let (width, height) = (f32::from(bounds.size.width), f32::from(bounds.size.height));
    if width < hairline || height < hairline {
        return;
    }
    let (left, mid) = (
        f32::from(bounds.origin.x),
        f32::from(bounds.origin.y) + height / 2.0,
    );
    let rect = |x: f32, y0: f32, w: f32, y1: f32| {
        Bounds::new(point(px(x), px(y0)), gpui_kit::size(px(w), px(y1 - y0)))
    };
    window.paint_quad(fill(
        rect(left, mid - hairline / 2.0, width, mid + hairline / 2.0),
        theme::color(tk::ColorRole::Border),
    ));
    let Some(summary) = summary else { return };
    let columns = ((width * window.scale_factor()).round() as usize).clamp(1, MAX_COLUMNS);
    let step = width / columns as f32;
    let half = height / 2.0;
    let (done, rest) = (
        theme::color(tk::ColorRole::Accent),
        theme::color(tk::ColorRole::Faint),
    );
    for (i, Peak { min, max, rms }) in summary.peaks(columns).into_iter().enumerate() {
        let x = left + i as f32 * step;
        let ink = if (i as f32 + 0.5) / columns as f32 <= played {
            done
        } else {
            rest
        };
        let (top, bottom) = (
            mid - max.clamp(-1.0, 1.0) * half,
            mid - min.clamp(-1.0, 1.0) * half,
        );
        let (top, bottom) = (
            top.min(mid - hairline / 2.0),
            bottom.max(mid + hairline / 2.0),
        );
        window.paint_quad(fill(
            rect(x, top, step, bottom),
            ink.opacity(tk::DIM_OPACITY),
        ));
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
    let line = hairline.max(step);
    window.paint_quad(fill(
        rect(
            left + played.clamp(0.0, 1.0) * width - line / 2.0,
            f32::from(bounds.origin.y),
            line,
            f32::from(bounds.origin.y) + height,
        ),
        theme::color(tk::ColorRole::Foreground),
    ));
}

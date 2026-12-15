//! The time ruler over the waveform: ticks at a step that leaves room for a label between them,
//! timecode labels, and the selected region as a band with its two handles. Dragging on the ruler
//! selects a region (the player's listeners; this only draws).

use gpui_kit::*;
use graft_tokens as tk;

use crate::media::widgets::ScrubBounds;
use crate::theme::{self, StyledExt};

/// Tick steps (seconds), finest first.
const STEPS: [f64; 19] = [
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0,
    120.0, 300.0, 600.0,
];

/// Design height of the ruler.
pub fn ruler_height() -> f32 {
    tk::size(tk::Size::IconSmall) + tk::space(tk::Space::Xxs) + tk::space(tk::Space::Xxs)
}

/// A label for `t` precise enough for ticks `step` apart: `m:ss`, `m:ss.t` or `s.mmm`.
pub fn tick_label(t: f64, step: f64) -> String {
    let t = t.max(0.0);
    if step < 0.1 {
        return format!("{t:.3}");
    }
    let (m, s) = ((t / 60.0) as u64, t % 60.0);
    if step < 1.0 {
        format!("{m}:{s:04.1}")
    } else {
        format!("{m}:{:02}", s.round() as u64 % 60)
    }
}

/// The tick step for `span` seconds over `width` design px.
pub fn tick_step(span: f64, width: f32) -> f64 {
    let room = f64::from(tk::size(tk::Size::NodeSliderValue) + tk::space(tk::Space::S));
    let per_px = span / f64::from(width.max(1.0));
    STEPS
        .iter()
        .copied()
        .find(|s| s / per_px >= room)
        .unwrap_or(STEPS[STEPS.len() - 1])
}

/// The ruler for the visible seconds `view` at `width` design px, with `region`.
pub fn ruler(view: (f64, f64), width: f32, region: Option<(f64, f64)>, bounds: ScrubBounds) -> Div {
    let span = (view.1 - view.0).max(f64::EPSILON);
    let step = tick_step(span, width);
    let x_of = move |t: f64| ((t - view.0) / span) as f32;
    let mut el = div()
        .relative()
        .w_full()
        .h(theme::rem_of(ruler_height()))
        .overflow_hidden()
        .bg(theme::color(tk::ColorRole::Surface))
        .cursor_pointer()
        .child(
            canvas(
                move |b, _, _| bounds.set(b),
                move |b, (), window, _| {
                    let hairline = 1.0 / window.scale_factor();
                    let (left, top) = (f32::from(b.origin.x), f32::from(b.origin.y));
                    let (w, h) = (f32::from(b.size.width), f32::from(b.size.height));
                    if let Some((a, z)) = region {
                        let (x0, x1) = (x_of(a).clamp(0.0, 1.0), x_of(z).clamp(0.0, 1.0));
                        if x1 > x0 {
                            window.paint_quad(fill(
                                Bounds::new(
                                    point(px(left + x0 * w), px(top)),
                                    gpui_kit::size(px((x1 - x0) * w), px(h)),
                                ),
                                theme::color(tk::ColorRole::Accent).opacity(tk::DIM_OPACITY),
                            ));
                        }
                    }
                    let first = (view.0 / step).ceil() as i64;
                    let last = (view.1 / step).floor() as i64;
                    for n in first..=last {
                        let x = left + x_of(n as f64 * step) * w;
                        window.paint_quad(fill(
                            Bounds::new(
                                point(px(x), px(top + h / 2.0)),
                                gpui_kit::size(px(hairline), px(h / 2.0)),
                            ),
                            theme::color(tk::ColorRole::Faint),
                        ));
                    }
                    window.paint_quad(fill(
                        Bounds::new(
                            point(px(left), px(top + h - hairline)),
                            gpui_kit::size(px(w), px(hairline)),
                        ),
                        theme::color(tk::ColorRole::Border),
                    ));
                },
            )
            .absolute()
            .size_full(),
        );
    let first = (view.0 / step).ceil() as i64;
    let last = (view.1 / step).floor() as i64;
    for n in first..=last {
        let t = n as f64 * step;
        let x = x_of(t);
        if x > 0.97 {
            continue;
        }
        el = el.child(
            div()
                .absolute()
                .top_0()
                .left(relative(x))
                .pl(theme::rem_space(tk::Space::Xxs))
                .type_role_rem(tk::TypeRole::UiSmall)
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(tick_label(t, step)),
        );
    }
    el
}

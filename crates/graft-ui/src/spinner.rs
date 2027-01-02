//! The mark of "busy": a faint ring with a bright arc that turns once a second. It paints itself about the middle
//! of its box, so it cannot wobble. It asks for the next picture only while it was just drawn where it can be
//! seen: not in a hidden window, not scrolled out of sight, and not at all with reduced motion, where the arc
//! stands. Only the view that holds it is drawn again; the views GPUI keeps stay as they are. Beside a run that uses the
//! graphics card it turns at the slow pace (`pace`).

use gpui_kit::*;
use graft_tokens::activity as act;
use std::collections::{HashMap, HashSet};
use std::f32::consts::{FRAC_PI_2, TAU};

#[derive(Default)]
struct Turning {
    /// The views that wait for their next picture, so that two spinners in one view ask once.
    waiting: HashSet<EntityId>,
    /// The views that go on once their window can be seen again.
    hidden: HashMap<EntityId, Subscription>,
    #[cfg(test)]
    painted: usize,
}

impl Global for Turning {}

/// A spinner `side` wide and high.
pub fn spinner(side: Pixels, ink: Hsla) -> impl IntoElement {
    let paint = move |bounds: Bounds<Pixels>, (): (), window: &mut Window, cx: &mut App| {
        let still = cx.reduce_motion();
        let turn = if still {
            0.0
        } else {
            let clock = crate::canvas::clock().as_secs_f64();
            (clock / act::SPIN_PERIOD.as_secs_f64()).fract() as f32
        };
        draw(window, bounds, turn, ink);
        #[cfg(test)]
        {
            cx.default_global::<Turning>().painted += 1;
        }
        go_on(bounds, window, cx);
    };
    canvas(|_, _, _| (), paint).size(side).flex_none()
}

fn draw(window: &mut Window, bounds: Bounds<Pixels>, turn: f32, ink: Hsla) {
    let side = f32::from(bounds.size.width);
    let width = (side * act::SPIN_STROKE).max(1.5);
    let radius = side * act::SPIN_RADIUS;
    let middle = bounds.center();
    // From twelve o'clock, clockwise.
    let mut ring = |from: f32, share: f32, color: Hsla| {
        let steps = (share * act::SPIN_STEPS).ceil() as usize;
        let at = |i: usize| {
            let a = (from + share * i as f32 / steps as f32) * TAU - FRAC_PI_2;
            point(
                middle.x + px(radius * a.cos()),
                middle.y + px(radius * a.sin()),
            )
        };
        let options = StrokeOptions {
            line_width: width.into(),
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..StrokeOptions::default()
        };
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
        path.move_to(at(0));
        for i in 1..=steps {
            path.line_to(at(i));
        }
        if let Ok(path) = path.build() {
            window.paint_path(path, color);
        }
    };
    ring(0.0, 1.0, ink.opacity(act::SPIN_TRACK));
    ring(turn, act::SPIN_ARC, ink);
}

/// Asks for the next picture of the view that is being drawn, for what moves at `bounds`.
pub(crate) fn go_on(bounds: Bounds<Pixels>, window: &mut Window, cx: &mut App) {
    if cx.reduce_motion() || !bounds.intersects(&window.content_mask().bounds) {
        return;
    }
    let view = window.current_view();
    if !window.is_visible() {
        let seen = window.observe_window_visibility(move |visibility, _, cx| {
            if visibility.is_visible() {
                cx.notify(view);
            }
        });
        cx.default_global::<Turning>().hidden.insert(view, seen);
        return;
    }
    if crate::pace::slow(cx) {
        crate::pace::next_beat(view, cx);
        return;
    }
    if !cx.default_global::<Turning>().waiting.insert(view) {
        return;
    }
    // A timer and not the display's own beat: a fast display is not drawn more often than this.
    let timer = cx.background_executor().timer(act::SPIN_PACE);
    cx.spawn(async move |cx| {
        timer.await;
        cx.update(|cx| {
            cx.default_global::<Turning>().waiting.remove(&view);
            cx.notify(view);
        });
    })
    .detach();
}

/// How many pictures of a spinner were painted since the app started.
#[cfg(test)]
pub(crate) fn painted(cx: &App) -> usize {
    cx.try_global::<Turning>().map_or(0, |t| t.painted)
}

//! What moves slowly while something goes on: a mark that breathes, the light over the words of a line, and the grey shapes
//! of what is not here yet. They go by one clock and ask for their next picture as the spinner does: only in sight, at the
//! slow pace beside a run that uses the graphics card, and never with reduced motion, where they stand still.

use gpui_kit::component::Colorize as _;
use gpui_kit::*;
use graft_tokens as tk;
use graft_tokens::activity as act;
use std::ops::Range;
use std::time::Duration;

use crate::theme;

/// How far something that takes `period` is, 0..1.
fn phase(period: Duration, cx: &App) -> f32 {
    if cx.reduce_motion() {
        return 0.0;
    }
    (crate::canvas::clock().as_secs_f64() / period.as_secs_f64()).fract() as f32
}

/// Lies over what moves and asks for its next picture.
fn goes_on() -> impl IntoElement {
    let paint = |bounds: Bounds<Pixels>, (): (), window: &mut Window, cx: &mut App| {
        crate::spinner::go_on(bounds, window, cx);
    };
    canvas(|_, _, _| (), paint).absolute().inset_0()
}

/// A mark that breathes.
pub fn pulse(mark: Svg) -> impl IntoElement {
    Pulse(mark)
}

#[derive(IntoElement)]
struct Pulse(Svg);

impl RenderOnce for Pulse {
    fn render(self, _: &mut Window, cx: &mut App) -> impl IntoElement {
        let level = pulsating_between(0.35, 1.0)(phase(act::PULSE_PERIOD, cx));
        div()
            .relative()
            .flex_none()
            .child(self.0.opacity(level))
            .child(goes_on())
    }
}

/// A grey shape in the place of what is not here yet. Its size and corners are the caller's.
#[derive(IntoElement)]
pub struct Skeleton {
    style: StyleRefinement,
}

impl Skeleton {
    pub fn new() -> Self {
        Self {
            style: StyleRefinement::default(),
        }
    }
}

impl Styled for Skeleton {
    fn style(&mut self) -> &mut StyleRefinement {
        &mut self.style
    }
}

impl RenderOnce for Skeleton {
    fn render(self, _: &mut Window, cx: &mut App) -> impl IntoElement {
        let swell = bounce(ease_in_out)(phase(act::SHEEN_PERIOD, cx));
        let mut shape = div()
            .relative()
            .w_full()
            .bg(theme::color(tk::ColorRole::Field))
            .opacity(1.0 - swell * act::SHAPE_FADE);
        shape.style().refine(&self.style);
        shape.child(goes_on())
    }
}

/// Muted words with a light that goes over them.
pub fn sheen(text: impl Into<SharedString>) -> impl IntoElement {
    Sheen(text.into())
}

#[derive(IntoElement)]
struct Sheen(SharedString);

impl RenderOnce for Sheen {
    fn render(self, _: &mut Window, cx: &mut App) -> impl IntoElement {
        let ink = theme::color(tk::ColorRole::Muted);
        let light = match cx.reduce_motion() {
            true => Vec::new(),
            false => lit(&self.0, phase(act::SHEEN_PERIOD, cx)),
        };
        let bright = ink.mix_oklab(theme::color(tk::ColorRole::Foreground), 0.2);
        let light = light.into_iter().map(|(letter, strength)| {
            let color = ink.blend(bright.opacity(strength));
            (letter, HighlightStyle::color(color))
        });
        div()
            .relative()
            .min_w_0()
            .child(StyledText::new(self.0).with_highlights(light))
            .child(goes_on())
    }
}

/// The letters in the light, and how strong it is on each. It comes in at the left and goes out at the right.
fn lit(text: &str, phase: f32) -> Vec<(Range<usize>, f32)> {
    let all = text.chars().count() as f32;
    let over = act::SHEEN_SPREAD + 0.05;
    let middle = phase * (1.0 + 2.0 * over) - over;
    let letters = text.char_indices().enumerate();
    let lit = letters.filter_map(|(n, (at, c))| {
        let away = ((n as f32 + 0.5) / all - middle).abs() / act::SHEEN_SPREAD;
        let strength = 1.0 - (1.0 - act::SHEEN_PEAK).powf(1.0 - away);
        (away < 1.0).then(|| (at..at + c.len_utf8(), strength))
    });
    lit.collect()
}

#[cfg(test)]
mod tests {
    use super::lit;
    use graft_tokens::activity::SHEEN_PEAK;

    #[test]
    fn the_light_goes_over_the_words_from_left_to_right() {
        let words = "Größer Ω machen";
        assert!(lit(words, 0.0).is_empty() && lit(words, 1.0).is_empty());
        let brightest =
            |phase: f32| {
                let lit = lit(words, phase);
                assert!(lit.iter().all(
                    |(at, s)| words.get(at.clone()).is_some() && (0.0..=SHEEN_PEAK).contains(s)
                ));
                lit.into_iter()
                    .max_by(|a, b| a.1.total_cmp(&b.1))
                    .map(|(at, _)| at.start)
            };
        let at: Vec<usize> = [0.25, 0.5, 0.75]
            .map(|p| brightest(p).expect("light"))
            .into();
        assert!(at.is_sorted() && at[0] < at[2], "{at:?}");
        assert!(lit("", 0.5).is_empty());
    }
}

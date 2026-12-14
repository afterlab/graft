//! The stems view of the audio player: the rows under the waveform (solo, mute and gain of each lane,
//! "Apply"), the read-only lane of placed clips, and the mix the audio output plays. The lanes are the
//! player's tracks; their state is [`StemLane`](crate::media::stems::StemLane).

use gpui_kit::*;
use graft_tokens as tk;

use super::{output::Source, player::AudioPlayer, view::row_height};
use crate::icons::{Icon, icon_rem};
use crate::media::{
    MediaEvent,
    stems::{self, GAIN_MAX_DB, GAIN_MIN_DB, GAIN_STEP_DB, clip_span},
    widgets::{button, label},
};
use crate::theme;

/// Room one lane's waveform needs (design px).
fn lane_min() -> f32 {
    row_height()
}

/// One placed clip to paint: its sub-row, its span in seconds, and whether its stem is heard.
struct Span {
    row: usize,
    start: f64,
    end: f64,
    heard: bool,
}

impl AudioPlayer {
    pub fn is_stems(&self) -> bool {
        !self.stems.is_empty()
    }

    /// The clips of the read-only lane (a `PlaceAt` node on a stem's output).
    pub fn set_placed(&mut self, placed: Vec<stems::PlacedClip>, cx: &mut Context<Self>) {
        if self.placed != placed {
            self.placed = placed;
            cx.notify();
        }
    }

    /// The lane state, in lane order (the ports that have a sound).
    #[cfg(feature = "dev")]
    pub fn stem_lanes(&self) -> &[stems::StemLane] {
        &self.stems
    }

    /// The waveform area a stems view needs at least.
    pub(super) fn stems_min_wave(&self) -> f32 {
        lane_min() * self.stems.len() as f32
    }

    fn placed_row(&self) -> bool {
        self.is_stems() && !self.placed.is_empty()
    }

    /// Height of the lane rows, the Apply row and the placed-clips lane.
    pub fn stems_height(&self) -> f32 {
        if !self.is_stems() {
            return 0.0;
        }
        let lanes = row_height() * (self.stems.len() + 1) as f32;
        let placed = if self.placed_row() { lane_min() } else { 0.0 };
        lanes + placed
    }

    /// The mix the audio output plays: every lane's sound at its gain (0 when it is not heard).
    pub(super) fn remix(&mut self) {
        let sources = self
            .tracks
            .iter()
            .enumerate()
            .filter_map(|(i, t)| {
                Some(Source {
                    pcm: t.pcm.clone()?,
                    gain: stems::linear_gain(&self.stems, i),
                })
            })
            .collect();
        self.clock.set_mix(sources);
    }

    pub fn toggle_solo(&mut self, lane: usize, cx: &mut Context<Self>) {
        if let Some(l) = self.stems.get_mut(lane) {
            l.solo = !l.solo;
            self.remix();
            cx.notify();
        }
    }

    pub fn toggle_mute(&mut self, lane: usize, cx: &mut Context<Self>) {
        if let Some(l) = self.stems.get_mut(lane) {
            l.mute = !l.mute;
            self.remix();
            cx.notify();
        }
    }

    /// Change a lane's gain by `delta_db` (0 and `reset`: back to 0 dB).
    pub fn nudge_gain(&mut self, lane: usize, delta_db: f64, cx: &mut Context<Self>) {
        if let Some(l) = self.stems.get_mut(lane) {
            l.gain_db = if delta_db == 0.0 {
                0.0
            } else {
                (l.gain_db + delta_db).clamp(GAIN_MIN_DB, GAIN_MAX_DB)
            };
            self.remix();
            cx.notify();
        }
    }

    /// "Apply": tell the host the mix to write as nodes.
    pub fn apply_stems(&mut self, cx: &mut Context<Self>) {
        cx.emit(MediaEvent::ApplyStems(stems::mix_of(&self.stems)));
    }

    /// Whether lane `i` is drawn at full strength.
    pub(super) fn lane_heard(&self, i: usize) -> bool {
        if self.is_stems() {
            stems::audible(&self.stems, i)
        } else {
            i == self.active
        }
    }

    fn spans(&self) -> (Vec<Span>, usize) {
        let mut rows: Vec<&str> = Vec::new();
        let spans = self
            .placed
            .iter()
            .filter_map(|c| {
                let lane = self.stems.iter().position(|l| l.port == c.port)?;
                let len = self.tracks.get(lane)?.duration();
                let (start, end) = clip_span(c, len);
                let row = rows.iter().position(|p| *p == c.port).unwrap_or_else(|| {
                    rows.push(&self.stems[lane].port);
                    rows.len() - 1
                });
                Some(Span {
                    row,
                    start,
                    end,
                    heard: stems::audible(&self.stems, lane),
                })
            })
            .collect();
        (spans, rows.len().max(1))
    }

    /// The read-only lane of placed clips, on the waveform's time axis.
    fn placed_lane(&self) -> Div {
        let (spans, rows) = self.spans();
        let view = self.visible_range();
        div()
            .relative()
            .w_full()
            .h(theme::rem_of(lane_min()))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .child(
                canvas(
                    |_, _, _| (),
                    move |b, (), window, _| {
                        let (left, top) = (f32::from(b.origin.x), f32::from(b.origin.y));
                        let (w, h) = (f32::from(b.size.width), f32::from(b.size.height));
                        let span = (view.1 - view.0).max(f64::EPSILON);
                        let row_h = h / rows as f32;
                        for s in &spans {
                            let x0 = (((s.start - view.0) / span) as f32).clamp(0.0, 1.0);
                            let x1 = (((s.end - view.0) / span) as f32).clamp(0.0, 1.0);
                            if x1 <= x0 {
                                continue;
                            }
                            let role = if s.heard {
                                tk::ColorRole::Accent
                            } else {
                                tk::ColorRole::Faint
                            };
                            let y = top + s.row as f32 * row_h + 1.0;
                            let clip = Bounds::new(
                                point(px(left + x0 * w), px(y)),
                                gpui_kit::size(px((x1 - x0) * w), px((row_h - 2.0).max(1.0))),
                            );
                            window.paint_quad(fill(
                                clip,
                                theme::color(role).opacity(tk::DIM_OPACITY),
                            ));
                        }
                    },
                )
                .absolute()
                .size_full(),
            )
            .child(
                div()
                    .absolute()
                    .top_0()
                    .left_0()
                    .px(theme::rem_space(tk::Space::Xs))
                    .child(label("Placed clips (read-only)", tk::ColorRole::Faint)),
            )
    }

    /// The rows under the waveform of a stems view.
    pub(super) fn stem_rows(&self, cx: &mut Context<Self>) -> Div {
        let mut rows = div().w_full().flex().flex_col();
        if self.placed_row() {
            rows = rows.child(self.placed_lane());
        }
        for (i, lane) in self.stems.iter().enumerate() {
            let heard = stems::audible(&self.stems, i);
            let ink = if heard {
                tk::ColorRole::Foreground
            } else {
                tk::ColorRole::Faint
            };
            let on = |flag: bool| {
                if flag {
                    tk::ColorRole::OnAccent
                } else {
                    tk::ColorRole::Muted
                }
            };
            let gain = if lane.gain_db.abs() < 0.05 {
                "0 dB".to_owned()
            } else {
                format!("{:+.0} dB", lane.gain_db)
            };
            rows = rows.child(
                div()
                    .w_full()
                    .h(theme::rem_of(row_height()))
                    .px(theme::rem_space(tk::Space::Xs))
                    .flex()
                    .items_center()
                    .gap(theme::rem_space(tk::Space::Xxs))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .child(label(lane.label.clone(), ink).truncate()),
                    )
                    .child(
                        button(("solo", i), lane.solo)
                            .child(label("S", on(lane.solo)))
                            .on_click(
                                cx.listener(move |p, _: &ClickEvent, _, cx| p.toggle_solo(i, cx)),
                            ),
                    )
                    .child(
                        button(("mute", i), lane.mute)
                            .child(label("M", on(lane.mute)))
                            .on_click(
                                cx.listener(move |p, _: &ClickEvent, _, cx| p.toggle_mute(i, cx)),
                            ),
                    )
                    .child(
                        button(("gain-down", i), false)
                            .child(icon_rem(
                                Icon::Minus,
                                tk::Size::IconSmall,
                                tk::ColorRole::Muted,
                            ))
                            .on_click(cx.listener(move |p, _: &ClickEvent, _, cx| {
                                p.nudge_gain(i, -GAIN_STEP_DB, cx)
                            })),
                    )
                    .child(
                        button(("gain-reset", i), false)
                            .child(label(gain, tk::ColorRole::Muted))
                            .on_click(cx.listener(move |p, _: &ClickEvent, _, cx| {
                                p.nudge_gain(i, 0.0, cx)
                            })),
                    )
                    .child(
                        button(("gain-up", i), false)
                            .child(icon_rem(
                                Icon::Plus,
                                tk::Size::IconSmall,
                                tk::ColorRole::Muted,
                            ))
                            .on_click(cx.listener(move |p, _: &ClickEvent, _, cx| {
                                p.nudge_gain(i, GAIN_STEP_DB, cx)
                            })),
                    ),
            );
        }
        rows.child(
            div()
                .w_full()
                .h(theme::rem_of(row_height()))
                .px(theme::rem_space(tk::Space::Xs))
                .flex()
                .items_center()
                .justify_end()
                .gap(theme::rem_space(tk::Space::Xs))
                .child(label("Writes a Mix audio list node", tk::ColorRole::Faint))
                .child(
                    Self::text_button("apply-stems", "Apply", false)
                        .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.apply_stems(cx))),
                ),
        )
    }
}

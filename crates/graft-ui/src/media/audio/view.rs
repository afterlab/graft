//! The audio player's element: the ruler (drag to select a region), the waveform or spectrogram
//! (click or drag to scrub, drag a region edge to move it, Ctrl+wheel to zoom, Shift+wheel to pan
//! while zoomed), the transport (play / pause, time, sample-rate line, A/B, loop) and the tools row
//! (zoom, fit, spectrogram, region timecodes with peak, RMS and integrated loudness, loudness match).
//! Sizes are rems of token values, as in the video player.

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    loudness::db,
    player::{AudioPlayer, AudioState, Drag, ZOOM_STEP},
    ruler::{ruler, ruler_height},
    waveform::{Lane, WaveView, waveform},
};
use crate::icons::{Icon, icon_rem};
use crate::media::widgets::{button, label, timecode};
use crate::{opener, popup};
use crate::theme::{self, StyledExt};

/// Design height of one transport row with its padding.
pub(super) fn row_height() -> f32 {
    tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0
}

/// Design height of everything but the waveform: the ruler and the two transport rows.
pub fn audio_transport_height() -> f32 {
    ruler_height() + row_height() + row_height() - tk::space(tk::Space::Xs)
}

/// A decibel figure for the readout.
fn db_text(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.1}")
    } else {
        "-inf".to_owned()
    }
}

impl AudioPlayer {
    fn wave_view(&self) -> WaveView {
        let lanes = self
            .tracks
            .iter()
            .enumerate()
            .map(|(i, t)| Lane {
                summary: t.summary.clone(),
                pcm: t.pcm.clone(),
                strong: self.lane_heard(i),
            })
            .collect();
        WaveView {
            lanes,
            view: self.visible_range(),
            cursor: self.position(),
            region: self.region,
            beat: self.beat(),
            waves: !(self.spectrogram && self.spectrum.is_some()),
        }
    }

    /// Fraction of the width within which a press grabs a region edge.
    fn edge_tolerance(&self) -> f32 {
        tk::size(tk::Size::NodeResizeHandle) / 2.0 / self.layout.width.max(1.0)
    }

    fn on_wheel(&mut self, e: &ScrollEvent, cx: &mut Context<Self>) {
        let (dx, dy) = match e.delta {
            ScrollDelta::Pixels(p) => (f32::from(p.x), f32::from(p.y)),
            ScrollDelta::Lines(l) => (l.x, l.y),
        };
        if (e.modifiers.control || e.modifiers.platform) && dy != 0.0 {
            let at = self
                .scrub_bounds
                .fraction(e.position.x)
                .map(|f| self.time_at(f));
            self.zoom_by(if dy > 0.0 { ZOOM_STEP } else { 1.0 / ZOOM_STEP }, at, cx);
            cx.stop_propagation();
        } else if self.zoomed() && (e.modifiers.shift || dx.abs() > dy.abs()) {
            let d = if dx.abs() > dy.abs() { dx } else { dy };
            let (a, b) = self.visible_range();
            // A notch moves a tenth of the view.
            self.pan_by(-f64::from(d.signum()) * (b - a) / 10.0, cx);
            cx.stop_propagation();
        }
    }

    fn ruler_row(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let bounds = self.ruler_bounds.clone();
        let down = bounds.clone();
        div()
            .id("ruler")
            .w_full()
            .child(ruler(
                self.visible_range(),
                self.layout.width,
                self.region,
                bounds,
            ))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    if this.pcm().is_none() {
                        return;
                    }
                    if let Some(f) = down.fraction(e.position.x) {
                        if this.grab_edge(f, this.edge_tolerance()) {
                            cx.notify();
                            return;
                        }
                        let t = this.snap(this.time_at(f), e.modifiers.shift);
                        this.select_from(t, cx);
                    }
                }),
            )
            .on_scroll(cx.listener(|this, e: &ScrollEvent, _, cx| this.on_wheel(e, cx)))
    }

    fn wave(&mut self, cx: &mut Context<Self>) -> Stateful<Div> {
        let bounds = self.scrub_bounds.clone();
        let down_bounds = bounds.clone();
        let mut area = div()
            .id("wave")
            .relative()
            .w_full()
            .h(theme::rem_of(self.wave_height()))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    if let Some(f) = down_bounds.fraction(e.position.x) {
                        if this.grab_edge(f, this.edge_tolerance()) {
                            cx.notify();
                            return;
                        }
                        let t = this.time_at(f);
                        this.scrub_time(t, cx);
                    }
                }),
            )
            .on_scroll(cx.listener(|this, e: &ScrollEvent, _, cx| this.on_wheel(e, cx)));
        if self.state != AudioState::Failed {
            if self.spectrogram
                && let Some((_, image)) = &self.spectrum
            {
                area = area.child(
                    img(image.clone())
                        .absolute()
                        .size_full()
                        .object_fit(ObjectFit::Fill),
                );
            }
            area = area.child(waveform(self.wave_view(), bounds.clone()));
        }
        let status = match self.state {
            AudioState::Loading => Some(("Loading", tk::ColorRole::Muted)),
            AudioState::Failed => None,
            _ if self.streaming && self.duration() <= 0.0 => {
                Some(("Waiting for audio", tk::ColorRole::Muted))
            }
            _ if self.track().summary.is_none() => Some(("No audio", tk::ColorRole::Muted)),
            _ => None,
        };
        if let Some((text, role)) = status {
            area = area.child(self.message(text, role));
        }
        if let Some(error) = self.error().filter(|_| self.state == AudioState::Failed) {
            area = area.child(self.message(error.to_owned(), tk::ColorRole::Error));
        }
        opener::opens(area, self.track().source.clone())
    }

    /// While a drag runs, follow the pointer anywhere in the window.
    fn drag_overlay(&self, cx: &mut Context<Self>) -> Option<Canvas<()>> {
        self.drag?;
        let (entity, bounds) = (cx.entity().downgrade(), self.scrub_bounds.clone());
        Some(
            canvas(
                |_, _, _| (),
                move |_, (), window, _| {
                    let (on_move, track) = (entity.clone(), bounds.clone());
                    window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                        if phase == DispatchPhase::Bubble
                            && let Some(f) = track.fraction(e.position.x)
                        {
                            let free = e.modifiers.shift;
                            let _ = on_move.update(cx, |p, cx| match p.drag {
                                Some(Drag::Scrub { .. }) => {
                                    let t = p.time_at(f);
                                    p.scrub_time(t, cx);
                                }
                                Some(_) => {
                                    let t = p.snap(p.time_at(f), free);
                                    p.drag_region(t, cx);
                                }
                                None => {}
                            });
                        }
                    });
                    let on_up = entity.clone();
                    window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                        if phase == DispatchPhase::Bubble {
                            let _ = on_up.update(cx, |p, cx| match p.drag {
                                Some(Drag::Scrub { .. }) => p.scrub_end(cx),
                                Some(_) => p.end_region(cx),
                                None => {}
                            });
                        }
                    });
                },
            )
            .absolute()
            .size_full(),
        )
    }

    fn message(&self, text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
        div()
            .absolute()
            .top_0()
            .left_0()
            .w_full()
            .p(theme::rem_space(tk::Space::S))
            .type_role_rem(tk::TypeRole::UiSmall)
            .text_color(theme::color(role))
            .child(text.into())
    }

    fn icon_button(id: &'static str, icon: Icon, on: bool) -> Stateful<Div> {
        let ink = if on {
            tk::ColorRole::OnAccent
        } else {
            tk::ColorRole::Muted
        };
        button(id, on).child(icon_rem(icon, tk::Size::IconSmall, ink))
    }

    pub(super) fn text_button(id: &'static str, text: &'static str, on: bool) -> Stateful<Div> {
        let ink = if on {
            tk::ColorRole::OnAccent
        } else {
            tk::ColorRole::Muted
        };
        button(id, on).child(label(text, ink))
    }

    fn transport(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let playing = self.state == AudioState::Playing;
        let (glyph, ink) = if playing {
            (Icon::Pause, tk::ColorRole::OnAccent)
        } else {
            (Icon::Play, tk::ColorRole::Foreground)
        };
        let format = self.pcm().map_or_else(String::new, |p| {
            format!(
                "{:.1} kHz {}{}",
                f64::from(p.rate) / 1000.0,
                if p.channels == 1 { "mono" } else { "stereo" },
                if self.streaming { " (streaming)" } else { "" }
            )
        });
        let (note, note_role) = match self.note() {
            Some(n) => (n, tk::ColorRole::Warn),
            None => (format, tk::ColorRole::Faint),
        };
        let tip = SharedString::from(note.clone());
        // The sample-rate line only where there is room for it beside the time (wider than a panel minimum).
        let roomy = self.layout.width >= tk::size(tk::Size::PanelMinWidth);
        let mut row = div()
            .w_full()
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xxs))
            .child(
                button("play", playing)
                    .child(icon_rem(glyph, tk::Size::IconSmall, ink))
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.toggle(cx))),
            )
            .child(
                label(
                    format!(
                        "{} / {}",
                        timecode(self.position()),
                        timecode(self.duration())
                    ),
                    tk::ColorRole::Muted,
                )
                .flex_none(),
            )
            .child(
                div()
                    .id("audio-note")
                    .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .justify_end()
                    .child(
                        label(
                            if roomy || self.note().is_some() {
                                note
                            } else {
                                String::new()
                            },
                            note_role,
                        )
                        .truncate(),
                    ),
            );
        if self.is_pair() {
            for (side, name) in [(0usize, "A"), (1, "B")] {
                row = row.child(
                    Self::text_button(
                        if side == 0 { "side-a" } else { "side-b" },
                        name,
                        self.active == side,
                    )
                    .on_click(cx.listener(move |p, _: &ClickEvent, _, cx| p.set_active(side, cx))),
                );
            }
        }
        let extra = self.extra.clone().map(|f| f(window, cx));
        row.child(
            Self::icon_button("loop", Icon::Repeat, self.looping).on_click(cx.listener(
                |p, _: &ClickEvent, _, cx| {
                    let looping = !p.looping;
                    p.set_looping(looping, cx);
                },
            )),
        )
        .children(extra)
    }

    /// Region timecodes, peak and RMS (dBFS) and integrated loudness of the region (or the whole sound).
    pub(super) fn readout(&self) -> String {
        let track = self.track();
        let Some(pcm) = track.pcm.as_ref() else {
            return String::new();
        };
        let rate = f64::from(pcm.rate);
        let (a, b) = self.region.unwrap_or((0.0, track.duration()));
        let mut parts = Vec::new();
        if let Some((s, e)) = self.region {
            parts.push(format!("{}-{} ({:.2} s)", timecode(s), timecode(e), e - s));
        }
        if let Some(lufs) = track.loudness.as_ref().and_then(|l| l.integrated(a..b)) {
            parts.push(format!("{lufs:.1} LUFS"));
        }
        if let Some(summary) = &track.summary {
            let p = summary.stats((a * rate)..(b * rate));
            parts.push(format!(
                "peak {} dB",
                db_text(db(p.max.abs().max(p.min.abs())))
            ));
            parts.push(format!("RMS {} dB", db_text(db(p.rms))));
        }
        parts.join("  ")
    }

    fn tools(&self, cx: &mut Context<Self>) -> Div {
        let mut row = div()
            .w_full()
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::Xxs))
            .child(Self::icon_button("zoom-out", Icon::Minus, false).on_click(
                cx.listener(|p, _: &ClickEvent, _, cx| p.zoom_by(1.0 / ZOOM_STEP, None, cx)),
            ))
            .child(
                Self::icon_button("zoom-in", Icon::Plus, false).on_click(cx.listener(
                    |p, _: &ClickEvent, _, cx| {
                        // Zoom in around the cursor while it is on screen.
                        let (a, b) = p.visible_range();
                        let at = Some(p.position()).filter(|t| (a..=b).contains(t));
                        p.zoom_by(ZOOM_STEP, at, cx);
                    },
                )),
            )
            .child(
                Self::icon_button("fit", Icon::Fit, false)
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.fit(cx))),
            )
            .children((!self.is_stems()).then(|| {
                Self::icon_button("spectrum", Icon::Grid, self.spectrogram).on_click(cx.listener(
                    |p, _: &ClickEvent, _, cx| {
                        let on = !p.spectrogram;
                        p.set_spectrogram(on, cx);
                    },
                ))
            }))
            .child({
                let readout = self.readout();
                let tip = SharedString::from(readout.clone());
                div()
                    .id("audio-readout")
                    .tooltip(move |window, cx| popup::tooltip(tip.clone(), window, cx))
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .child(label(readout, tk::ColorRole::Faint).truncate())
            });
        if self.is_pair() {
            row = row.child(
                Self::text_button("match", "Match", self.loudness_match).on_click(cx.listener(
                    |p, _: &ClickEvent, _, cx| {
                        let on = !p.loudness_match;
                        p.set_loudness_match(on, cx);
                    },
                )),
            );
        }
        row
    }
}

impl Render for AudioPlayer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for image in self.retired.drain(..) {
            let _ = window.drop_image(image);
        }
        self.tick(window);
        self.ensure_spectrum();
        let overlay = self.drag_overlay(cx);
        let sound = div()
            .debug_selector(|| "audio-wave".into())
            .w_full()
            .flex_none()
            .flex()
            .flex_col()
            .child(self.ruler_row(cx))
            .child(self.wave(cx))
            .children(self.is_stems().then(|| self.stem_rows(cx)));
        // The tools above the transport, so play and time sit on the bottom row as in the video player.
        let controls = div()
            .debug_selector(|| "audio-controls".into())
            .w_full()
            .flex_none()
            .px(theme::rem_space(tk::Space::Xs))
            .py(theme::rem_space(tk::Space::Xs))
            .flex()
            .flex_col()
            .gap(theme::rem_space(tk::Space::Xs))
            .child(self.tools(cx))
            .child(self.transport(window, cx));
        let root = div()
            .relative()
            .flex_none()
            .w(theme::rem_of(self.layout.width))
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::SurfaceSunken));
        match self.layout.stage {
            // In a panel: the waveform centred in what the controls leave, the controls on the bottom edge.
            Some(height) => root.h(theme::rem_of(height)).child(
                div()
                    .debug_selector(|| "audio-sound".into())
                    .w_full()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .flex_col()
                    .justify_center()
                    .overflow_hidden()
                    .child(sound),
            ),
            None => root.child(sound),
        }
        .child(controls)
        .children(overlay)
    }
}

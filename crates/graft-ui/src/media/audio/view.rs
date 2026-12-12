//! The audio player's element: the waveform (click or drag to scrub) and the transport (play /
//! pause, time, sample-rate line, loop). Sizes are rems of token values, as in the video player.

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    player::{AudioPlayer, AudioState},
    waveform::waveform,
};
use crate::icons::{Icon, icon_rem};
use crate::media::widgets::{button, label, timecode};
use crate::theme::{self, StyledExt};

/// Design height of the transport row with its padding.
pub fn audio_transport_height() -> f32 {
    tk::size(tk::Size::NodeControl) + tk::space(tk::Space::Xs) * 2.0
}

impl AudioPlayer {
    fn wave(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let fraction = match self.duration() {
            d if d > 0.0 => (self.position() / d) as f32,
            _ => 0.0,
        };
        let bounds = self.scrub_bounds.clone();
        let entity = cx.entity().downgrade();
        let dragging = self.scrub_resume.is_some();
        let down_bounds = bounds.clone();
        let mut area = div()
            .id("wave")
            .relative()
            .w_full()
            .h(theme::rem_of(self.layout.wave_height))
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    if let Some(f) = down_bounds.fraction(e.position.x) {
                        this.scrub_to(f, cx);
                    }
                }),
            );
        if self.state != AudioState::Failed {
            area = area.child(waveform(self.summary.clone(), fraction, bounds.clone()));
        }
        if dragging {
            // While scrubbing, follow the pointer anywhere in the window.
            area = area.child(
                canvas(
                    |_, _, _| (),
                    move |_, (), window, _| {
                        let (on_move, track) = (entity.clone(), bounds.clone());
                        window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                            if phase == DispatchPhase::Bubble
                                && let Some(f) = track.fraction(e.position.x)
                            {
                                let _ = on_move.update(cx, |p, cx| p.scrub_to(f, cx));
                            }
                        });
                        let on_up = entity.clone();
                        window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                            if phase == DispatchPhase::Bubble {
                                let _ = on_up.update(cx, |p, cx| p.scrub_end(cx));
                            }
                        });
                    },
                )
                .absolute()
                .size_full(),
            );
        }
        let status = match self.state {
            AudioState::Loading => Some(("Loading", tk::ColorRole::Muted)),
            AudioState::Failed => None,
            _ if self.summary.is_none() => Some(("No audio", tk::ColorRole::Muted)),
            _ => None,
        };
        if let Some((text, role)) = status {
            area = area.child(self.message(text, role));
        }
        if let Some(error) = self
            .error
            .as_ref()
            .filter(|_| self.state == AudioState::Failed)
        {
            area = area.child(self.message(error.clone(), tk::ColorRole::Error));
        }
        area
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

    fn transport(&self, cx: &mut Context<Self>) -> Div {
        let playing = self.state == AudioState::Playing;
        let (glyph, ink) = if playing {
            (Icon::Pause, tk::ColorRole::OnAccent)
        } else {
            (Icon::Play, tk::ColorRole::Foreground)
        };
        let format = self.pcm.as_ref().map_or_else(String::new, |p| {
            format!(
                "{:.1} kHz {}",
                f64::from(p.rate) / 1000.0,
                if p.channels == 1 { "mono" } else { "stereo" }
            )
        });
        let (note, note_role) = match self.note() {
            Some(n) => (n, tk::ColorRole::Warn),
            None => (format, tk::ColorRole::Faint),
        };
        // The sample-rate line only where there is room for it beside the time (wider than a panel minimum).
        let roomy = self.layout.width >= tk::size(tk::Size::PanelMinWidth);
        div()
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
                    .flex_1()
                    .min_w_0()
                    .overflow_hidden()
                    .flex()
                    .justify_end()
                    .child(label(
                        if roomy || self.note().is_some() {
                            note
                        } else {
                            String::new()
                        },
                        note_role,
                    )),
            )
            .child(
                button("loop", self.looping)
                    .child(icon_rem(
                        Icon::Repeat,
                        tk::Size::IconSmall,
                        if self.looping {
                            tk::ColorRole::OnAccent
                        } else {
                            tk::ColorRole::Muted
                        },
                    ))
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| {
                        let looping = !p.looping;
                        p.set_looping(looping, cx);
                    })),
            )
    }
}

impl Render for AudioPlayer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.tick(window);
        div()
            .flex_none()
            .w(theme::rem_of(self.layout.width))
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .child(self.wave(cx))
            .child(
                div()
                    .w_full()
                    .px(theme::rem_space(tk::Space::Xs))
                    .py(theme::rem_space(tk::Space::Xs))
                    .child(self.transport(cx)),
            )
    }
}

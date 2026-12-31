//! The player's element: the picture (frame, poster or status) sized from tokens and the clip's aspect,
//! and the transport (scrub bar, play / pause, frame step, time, loop). Sizes are rems of token
//! values, so the player scales with the canvas zoom inside node cards and is plain px elsewhere.

use gpui_kit::*;
use graft_tokens as tk;

use super::{model::PlayerState, player::VideoPlayer};
use crate::icons::{Icon, icon_rem};
use crate::media::widgets::{button, label, timecode};
use crate::opener;
use crate::theme::{self, StyledExt};

/// Design height of the transport: the scrub row and the button row with their padding.
pub fn transport_height() -> f32 {
    tk::size(tk::Size::SliderHandle)
        + tk::size(tk::Size::NodeControl)
        + tk::space(tk::Space::Xs) * 3.0
}

impl VideoPlayer {
    /// The picture on screen (frame, else poster) for a compare view; none after a failure.
    pub(crate) fn picture_image(&self) -> Option<std::sync::Arc<RenderImage>> {
        self.shown
            .as_ref()
            .or(self.poster.as_ref())
            .filter(|_| self.state != PlayerState::Failed)
            .map(|f| f.image.clone())
    }

    /// What to say instead of (or over) the picture: loading, waiting, failure.
    pub(crate) fn picture_status(&self) -> Option<(String, tk::ColorRole)> {
        match self.state {
            PlayerState::Loading => Some(("Loading".into(), tk::ColorRole::Muted)),
            PlayerState::Queued => Some(("Waiting for a decoder".into(), tk::ColorRole::Warn)),
            PlayerState::Failed => self.error.clone().map(|e| (e, tk::ColorRole::Error)),
            _ if self.shown.is_none() && self.poster.is_none() => {
                Some(("No frame".into(), tk::ColorRole::Muted))
            }
            _ => None,
        }
    }

    /// Width over height of the clip (16:9 until probed).
    pub(crate) fn aspect(&self) -> f32 {
        self.info.as_ref().map_or(16.0 / 9.0, |i| i.aspect as f32)
    }

    fn picture(&self, width: f32, cx: &mut Context<Self>) -> Stateful<Div> {
        let frame = self
            .shown
            .as_ref()
            .or(self.poster.as_ref())
            .filter(|_| self.state != PlayerState::Failed);
        let mut picture = div()
            .relative()
            .w(theme::rem_of(width))
            .h(theme::rem_of(self.picture_height(width)))
            .flex()
            .items_center()
            .justify_center()
            .overflow_hidden()
            .bg(theme::color(tk::ColorRole::CanvasBlack));
        if let Some(frame) = frame {
            picture = picture.child(
                img(frame.image.clone())
                    .size_full()
                    .object_fit(ObjectFit::Contain),
            );
            if let Some(overlay) = self.overlay.clone() {
                // The frame is fitted into the picture box (contain), so the overlay works in the box's bounds.
                let bounds = self.picture_bounds.clone();
                let elements = overlay(&frame.image, bounds.get(), self.hover, cx);
                picture = picture
                    .child(
                        canvas(move |b, _, _| bounds.set(b), |_, _, _, _| {})
                            .absolute()
                            .top_0()
                            .left_0()
                            .size_full(),
                    )
                    .on_mouse_move(cx.listener(|p, e: &MouseMoveEvent, _, cx| {
                        let inside = p.picture_bounds.get().contains(&e.position);
                        if inside || p.hover.is_some() {
                            p.hover = inside.then_some(e.position);
                            cx.notify();
                        }
                    }))
                    .children(elements);
            }
        }
        let status = match self.state {
            PlayerState::Loading => Some(("Loading", tk::ColorRole::Muted)),
            PlayerState::Queued => Some(("Waiting for a decoder", tk::ColorRole::Warn)),
            PlayerState::Failed => None,
            _ if frame.is_none() => Some(("No frame", tk::ColorRole::Muted)),
            _ => None,
        };
        if let Some((text, role)) = status {
            picture = picture.child(self.badge(text, role));
        }
        if let Some(error) = self
            .error
            .as_ref()
            .filter(|_| self.state == PlayerState::Failed)
        {
            picture = picture.child(
                div()
                    .p(theme::rem_space(tk::Space::S))
                    .type_role_rem(tk::TypeRole::UiSmall)
                    .text_color(theme::color(tk::ColorRole::Error))
                    .child(error.clone()),
            );
        }
        opener::opens(picture.id("video-frame"), self.file())
    }

    fn badge(&self, text: &'static str, role: tk::ColorRole) -> Div {
        div()
            .absolute()
            .top(theme::rem_space(tk::Space::Xs))
            .left(theme::rem_space(tk::Space::Xs))
            .px(theme::rem_space(tk::Space::Xs))
            .rounded(theme::rem_radius(tk::Radius::Small))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .type_role_rem(tk::TypeRole::UiSmallStrong)
            .text_color(theme::color(role))
            .child(text)
    }

    fn scrub_bar(&self, cx: &mut Context<Self>) -> Stateful<Div> {
        let fraction = self.info.as_ref().map_or(0.0, |i| {
            (self.display_position() / i.duration_s).clamp(0.0, 1.0) as f32
        });
        let bounds = self.scrub_bounds.clone();
        let entity = cx.entity().downgrade();
        let dragging = self.scrub_resume.is_some();
        let track = theme::rem_size(tk::Size::SliderTrack);
        let handle = theme::rem_size(tk::Size::SliderHandle);
        let (down_bounds, move_bounds) = (bounds.clone(), bounds.clone());
        div()
            .id("scrub")
            .w_full()
            .h(handle)
            .flex()
            .items_center()
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    if let Some(f) = down_bounds.fraction(e.position.x) {
                        this.scrub_to(f, cx);
                    }
                }),
            )
            .child(
                div()
                    .relative()
                    .w_full()
                    .h(track)
                    .rounded(theme::rem_radius(tk::Radius::Small))
                    .bg(theme::color(tk::ColorRole::Field))
                    .child(
                        div()
                            .absolute()
                            .left_0()
                            .top_0()
                            .h_full()
                            .w(relative(fraction))
                            .rounded(theme::rem_radius(tk::Radius::Small))
                            .bg(theme::color(tk::ColorRole::Accent)),
                    )
                    .child(
                        div()
                            .absolute()
                            .left(relative(fraction))
                            .top(theme::rem_of(
                                (tk::size(tk::Size::SliderTrack)
                                    - tk::size(tk::Size::SliderHandle))
                                    / 2.0,
                            ))
                            .ml(theme::rem_of(-tk::size(tk::Size::SliderHandle) / 2.0))
                            .size(handle)
                            .rounded_full()
                            .bg(theme::color(tk::ColorRole::Foreground)),
                    )
                    .child(
                        canvas(
                            move |b, _, _| bounds.set(b),
                            move |_, (), window, _| {
                                if !dragging {
                                    return;
                                }
                                // While scrubbing, follow the pointer anywhere in the window.
                                let on_move = entity.clone();
                                let bounds = move_bounds.clone();
                                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                                    if phase == DispatchPhase::Bubble
                                        && let Some(f) = bounds.fraction(e.position.x)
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
                    ),
            )
    }

    fn buttons(&self, window: &mut Window, cx: &mut Context<Self>) -> Div {
        let playing = matches!(self.state, PlayerState::Playing | PlayerState::Queued);
        let (glyph, ink) = if playing {
            (Icon::Pause, tk::ColorRole::OnAccent)
        } else {
            (Icon::Play, tk::ColorRole::Foreground)
        };
        let total = self.info.as_ref().map_or(0.0, |i| i.duration_s);
        // The frame number only where there is room for it beside the time (wider than a panel minimum).
        let roomy = self.layout.width >= tk::size(tk::Size::PanelMinWidth);
        let frame = self
            .shown_index()
            .filter(|_| roomy)
            .map_or_else(String::new, |i| format!("#{i}"));
        let extra = self.extra.clone().map(|f| f(window, cx));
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
                button("back", false)
                    .child(icon_rem(
                        Icon::StepBack,
                        tk::Size::IconSmall,
                        tk::ColorRole::Foreground,
                    ))
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.step(-1, cx))),
            )
            .child(
                button("fwd", false)
                    .child(icon_rem(
                        Icon::StepForward,
                        tk::Size::IconSmall,
                        tk::ColorRole::Foreground,
                    ))
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.step(1, cx))),
            )
            .child(
                label(
                    format!(
                        "{} / {}",
                        timecode(self.display_position()),
                        timecode(total)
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
                    .child(label(frame, tk::ColorRole::Faint)),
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
            .children(extra)
    }
}

impl Render for VideoPlayer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.tick(window);
        let width = self.layout.width;
        let controls = div()
            .debug_selector(|| "video-controls".into())
            .w_full()
            .flex_none()
            .flex()
            .flex_col()
            .gap(theme::rem_space(tk::Space::Xs))
            .px(theme::rem_space(tk::Space::Xs))
            .py(theme::rem_space(tk::Space::Xs))
            .child(self.scrub_bar(cx))
            .child(self.buttons(window, cx));
        let picture = self.picture(width, cx).debug_selector(|| "video-frame".into());
        let root = div()
            .flex_none()
            .w(theme::rem_of(width))
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::SurfaceSunken));
        match self.layout.stage {
            // In a panel: the picture centred on black in what the transport leaves, the transport on the bottom edge.
            Some(height) => root.h(theme::rem_of(height)).child(
                div()
                    .debug_selector(|| "video-picture".into())
                    .w_full()
                    .flex_1()
                    .min_h_0()
                    .flex()
                    .items_center()
                    .justify_center()
                    .overflow_hidden()
                    .bg(theme::color(tk::ColorRole::CanvasBlack))
                    .child(picture),
            ),
            None => root.child(picture),
        }
        .child(controls)
    }
}

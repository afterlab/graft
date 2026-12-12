//! The player's element: the picture (frame, poster or status) sized from tokens and the clip's aspect,
//! and the transport (scrub bar, play / pause, frame step, time, loop). Sizes are rems of token
//! values, so the player scales with the canvas zoom inside node cards and is plain px elsewhere.

use std::{cell::Cell, rc::Rc};

use gpui_kit::*;
use leaxer_tokens as tk;

use super::{model::PlayerState, player::VideoPlayer};
use crate::icons::{Icon, icon_rem};
use crate::theme::{self, StyledExt};

/// Design height of the transport: the scrub row and the button row with their padding.
pub fn transport_height() -> f32 {
    tk::size(tk::Size::SliderHandle)
        + tk::size(tk::Size::NodeControl)
        + tk::space(tk::Space::Xs) * 3.0
}

/// `m:ss.t`, or `h:mm:ss` past an hour.
fn timecode(t: f64) -> String {
    let t = t.max(0.0);
    let (h, m, s) = ((t / 3600.0) as u64, ((t / 60.0) as u64) % 60, t % 60.0);
    if h > 0 {
        format!("{h}:{m:02}:{:02}", s as u64)
    } else {
        format!("{m}:{s:04.1}")
    }
}

/// Shared between the scrub bar's paint (writes its bounds) and its pointer listeners (read them).
#[derive(Clone, Default)]
pub(super) struct ScrubBounds(Rc<Cell<Option<Bounds<Pixels>>>>);

impl ScrubBounds {
    fn fraction(&self, x: Pixels) -> Option<f32> {
        let b = self.0.get()?;
        let w = f32::from(b.size.width).max(f32::EPSILON);
        Some((f32::from(x - b.origin.x) / w).clamp(0.0, 1.0))
    }
}

fn button(id: impl Into<ElementId>, active: bool) -> Stateful<Div> {
    let side = theme::rem_size(tk::Size::NodeControl);
    div()
        .id(id)
        .flex_none()
        .h(side)
        .min_w(side)
        .px(theme::rem_space(tk::Space::Xxs))
        .flex()
        .items_center()
        .justify_center()
        .rounded(theme::rem_radius(tk::Radius::Small))
        .bg(theme::color(if active {
            tk::ColorRole::Accent
        } else {
            tk::ColorRole::Field
        }))
        .hover(|s| s.bg(theme::color(tk::ColorRole::BorderHover)))
        .cursor_pointer()
}

fn label(text: impl Into<SharedString>, role: tk::ColorRole) -> Div {
    div()
        .type_role_rem(tk::TypeRole::Value)
        .text_color(theme::color(role))
        .child(text.into())
}

impl VideoPlayer {
    fn picture(&self, width: f32) -> Div {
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
        picture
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
                            move |b, _, _| bounds.0.set(Some(b)),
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

    fn buttons(&self, cx: &mut Context<Self>) -> Div {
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
                    .child(label("-1", tk::ColorRole::Foreground))
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.step(-1, cx))),
            )
            .child(
                button("fwd", false)
                    .child(label("+1", tk::ColorRole::Foreground))
                    .on_click(cx.listener(|p, _: &ClickEvent, _, cx| p.step(1, cx))),
            )
            .child(
                label(
                    format!("{} / {}", timecode(self.display_position()), timecode(total)),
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
                        Icon::Undo,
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

impl Render for VideoPlayer {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.tick(window);
        let width = self.layout.width;
        div()
            .flex_none()
            .w(theme::rem_of(width))
            .flex()
            .flex_col()
            .bg(theme::color(tk::ColorRole::SurfaceSunken))
            .child(self.picture(width))
            .child(
                div()
                    .w_full()
                    .flex()
                    .flex_col()
                    .gap(theme::rem_space(tk::Space::Xs))
                    .px(theme::rem_space(tk::Space::Xs))
                    .py(theme::rem_space(tk::Space::Xs))
                    .child(self.scrub_bar(cx))
                    .child(self.buttons(cx)),
            )
    }
}

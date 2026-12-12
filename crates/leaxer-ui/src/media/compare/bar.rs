//! The slim draggable bar the compare view uses for the video position and the onion opacity, and the
//! window-wide pointer follow that keeps a drag going when the pointer leaves the bar.

use gpui_kit::*;
use leaxer_tokens as tk;

use super::viewer::{CompareView, Drag};
use crate::media::widgets::ScrubBounds;
use crate::theme;

impl CompareView {
    /// While `kind` is being dragged, follow the pointer anywhere in the window and end on release.
    pub(super) fn follow(
        &self,
        bounds: ScrubBounds,
        kind: Drag,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let active = self.drag == Some(kind);
        let entity = cx.entity().downgrade();
        let for_paint = bounds.clone();
        canvas(
            move |b, _, _| bounds.set(b),
            move |_, (), window, _| {
                if !active {
                    return;
                }
                let on_move = entity.clone();
                let measured = for_paint.clone();
                window.on_mouse_event(move |e: &MouseMoveEvent, phase, _, cx| {
                    if phase == DispatchPhase::Bubble
                        && let Some(f) = measured.fraction(e.position.x)
                    {
                        let _ = on_move.update(cx, |v, cx| v.drag_to(kind, f, cx));
                    }
                });
                let on_up = entity.clone();
                window.on_mouse_event(move |_: &MouseUpEvent, phase, _, cx| {
                    if phase == DispatchPhase::Bubble {
                        let _ = on_up.update(cx, |v, cx| v.drag_end(cx));
                    }
                });
            },
        )
        .absolute()
        .size_full()
    }

    /// A horizontal bar filled to `fraction`; a press on it starts dragging `kind`.
    pub(super) fn bar(
        &self,
        id: &'static str,
        fraction: f32,
        kind: Drag,
        bounds: &ScrubBounds,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let down = bounds.clone();
        let track = theme::rem_size(tk::Size::SliderTrack);
        let handle = theme::rem_size(tk::Size::SliderHandle);
        div()
            .id(id)
            .w_full()
            .h(handle)
            .flex()
            .items_center()
            .cursor_pointer()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| {
                    if let Some(f) = down.fraction(e.position.x) {
                        this.drag = Some(kind);
                        this.drag_to(kind, f, cx);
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
                    .child(self.follow(bounds.clone(), kind, cx)),
            )
    }
}

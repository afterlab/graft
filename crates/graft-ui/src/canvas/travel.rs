//! Moving around: the wheel (a zoom that eases in, sideways and up and down with Shift), Space held and dragged, the
//! arrows with nothing selected, and the canvas that follows a drag held at its edge.

use std::time::{Duration, Instant};

use gpui_kit::*;
use graft_tokens::{self as tk, canvas, zoom};

use super::gesture::Gesture;
use super::view::CanvasView;
use super::viewport::Viewport;

/// A zoom on its way: what is left of it, as a logarithm, so that notches add up.
struct Ease {
    anchor: Point<Pixels>,
    total: f32,
    done: f32,
    began: Instant,
}

#[derive(Default)]
pub struct Travel {
    /// Space is down: whether it has panned (a tap opens Add Node, a drag does not).
    pub(super) space: Option<bool>,
    ease: Option<Ease>,
    easing: Option<Task<()>>,
    following: Option<Task<()>>,
    activation: Option<Subscription>,
    /// The view a fit of the selection chose: asked again while it stands, the whole workflow is fitted.
    pub(super) selection_fit: Option<Viewport>,
}

/// How often a moving view is drawn again.
const TICK: Duration = Duration::from_millis(8);

impl CanvasView {
    /// A window that loses the keyboard never says that Space came up.
    pub(super) fn watch_space(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.travel.activation.is_none() {
            self.travel.activation = Some(cx.observe_window_activation(window, |this, window, cx| {
                if !window.is_window_active() && this.travel.space.take().is_some() {
                    cx.notify();
                }
            }));
        }
    }

    /// Goes to another view, over a moment; at once with reduced motion. Whatever else moves the view ends it.
    pub(super) fn jump(&mut self, to: Viewport, cx: &mut Context<Self>) {
        self.travel.ease = None;
        let from = self.viewport;
        let to = self.kept_in_view(from, to);
        if cx.reduce_motion() || from == to {
            self.viewport = to;
            self.travel.easing = None;
            cx.notify();
            return;
        }
        let began = cx.background_executor().now();
        self.travel.easing = Some(cx.spawn(async move |this, cx| {
            let mut last = from;
            loop {
                cx.background_executor().timer(TICK).await;
                let going = this.update(cx, |v, cx| {
                    if v.viewport != last {
                        return false;
                    }
                    let now = cx.background_executor().now();
                    let t = (now.saturating_duration_since(began).as_secs_f32() / canvas::minimap::JUMP.as_secs_f32()).min(1.0);
                    let at = 1.0 - (1.0 - t) * (1.0 - t);
                    let mix = |a: f32, b: f32| a + (b - a) * at;
                    last = Viewport {
                        center: point(mix(from.center.x, to.center.x), mix(from.center.y, to.center.y)),
                        zoom: mix(from.zoom.ln(), to.zoom.ln()).exp(),
                    };
                    if t >= 1.0 {
                        last = to;
                    }
                    v.viewport = last;
                    cx.notify();
                    t < 1.0
                });
                if !going.unwrap_or(false) {
                    break;
                }
            }
        }));
    }

    /// The view's middle goes to a place at once: a drag on the minimap.
    pub(super) fn centre_on(&mut self, center: Point<f32>, cx: &mut Context<Self>) {
        (self.travel.ease, self.travel.easing) = (None, None);
        self.viewport = self.kept_in_view(self.viewport, Viewport { center, ..self.viewport });
        cx.notify();
    }

    /// `to`, but never so far off that nothing of the workflow is left in view. A view that is off already (it was
    /// saved so) may stay where it is and come back.
    pub(super) fn kept_in_view(&self, from: Viewport, to: Viewport) -> Viewport {
        let (Some(content), Some(bounds)) = (self.content_bounds(), self.shared.bounds.get()) else { return to };
        let keep = f32::from(crate::theme::scaled(canvas::KEEP_IN_VIEW));
        let axis = |lo: f32, hi: f32, seen: Pixels, from: f32, at: f32| {
            let half = f32::from(seen) / to.zoom / 2.0;
            let strip = (keep / to.zoom).min(hi - lo).min(half);
            at.clamp((lo + strip - half).min(from), (hi - strip + half).max(from))
        };
        let center = point(
            axis(content.left(), content.right(), bounds.size.width, from.center.x, to.center.x),
            axis(content.top(), content.bottom(), bounds.size.height, from.center.y, to.center.y),
        );
        Viewport { center, ..to }
    }

    /// The view follows a drag, the wheel or the arrows by so much of the screen.
    pub(super) fn pan(&mut self, by: Point<Pixels>) {
        let from = self.viewport;
        let mut to = from;
        to.pan_by(by);
        self.viewport = self.kept_in_view(from, to);
    }

    /// Zooms by `factor` about `anchor`, over a moment; at once with reduced motion.
    pub(super) fn zoom_eased(&mut self, anchor: Point<Pixels>, factor: f32, cx: &mut Context<Self>) {
        let Some(bounds) = self.shared.bounds.get() else { return };
        if cx.reduce_motion() {
            self.viewport.zoom_about(anchor, factor, bounds);
            cx.notify();
            return;
        }
        let now = cx.background_executor().now();
        let left = self.travel.ease.as_ref().map_or(0.0, |e| e.total - e.done);
        // Only as far as the zoom can go, so that the way back starts at once.
        let to = (self.viewport.zoom.ln() + left + factor.ln()).clamp(zoom::MIN.ln(), zoom::MAX.ln());
        self.travel.ease = Some(Ease { anchor, total: to - self.viewport.zoom.ln(), done: 0.0, began: now });
        self.travel.easing = Some(cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor().timer(TICK).await;
                if !this.update(cx, |v, cx| v.ease_step(cx)).unwrap_or(false) {
                    break;
                }
            }
        }));
    }

    /// One step of the zoom on its way; false when it arrived.
    fn ease_step(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(bounds) = self.shared.bounds.get() else { return false };
        let now = cx.background_executor().now();
        let Some(ease) = self.travel.ease.as_mut() else { return false };
        let t = (now.saturating_duration_since(ease.began).as_secs_f32() / canvas::ZOOM_EASE.as_secs_f32()).min(1.0);
        let at = ease.total * (1.0 - (1.0 - t) * (1.0 - t));
        let (anchor, by) = (ease.anchor, at - ease.done);
        ease.done = at;
        self.viewport.zoom_about(anchor, by.exp(), bounds);
        cx.notify();
        if t >= 1.0 {
            self.travel.ease = None;
        }
        self.travel.ease.is_some()
    }

    /// What the wheel does with a modifier held or a touchpad: true when it was taken as a pan.
    pub(super) fn wheel_pans(&mut self, e: &ScrollEvent, window: &Window, cx: &mut Context<Self>) -> bool {
        if !e.modifiers.shift {
            return false;
        }
        let d = e.delta.pixel_delta(window.line_height());
        // Some systems turn Shift and the wheel into a sideways wheel themselves.
        let turned = d.x + d.y;
        let by = if e.modifiers.secondary(cx) { point(Pixels::ZERO, turned) } else { point(turned, Pixels::ZERO) };
        self.pan(by);
        true
    }

    /// Arrows with nothing selected move the view a tenth of the canvas.
    pub(super) fn pan_step(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) {
        let Some(bounds) = self.shared.bounds.get() else { return };
        self.pan(point(bounds.size.width * (-dx * canvas::PAN_STEP), bounds.size.height * (-dy * canvas::PAN_STEP)));
        cx.notify();
    }

    /// Space went down with the canvas listening: it is held until it is known to be a tap or a drag.
    pub(super) fn hold_space(&mut self, window: &Window, cx: &mut Context<Self>) -> bool {
        if !self.focus.is_focused(window) || self.palette.is_some() || self.context.is_some() || self.menu.is_some() {
            return false;
        }
        // A key that was given something else to do keeps it.
        if space_means() == SpaceKey::Other {
            return false;
        }
        if self.travel.space.is_none() {
            self.travel.space = Some(false);
            cx.notify();
        }
        true
    }

    pub(super) fn release_space(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(panned) = self.travel.space.take() else { return };
        cx.notify();
        if !panned && self.focus.is_focused(window) && matches!(self.gesture, Gesture::Idle) && space_means() == SpaceKey::AddNode {
            let at = self.drop_point();
            self.open_palette(at, None, window, cx);
        }
    }

    /// While Space is held, a sheet over the canvas takes the press, so no card under it acts on it.
    pub(super) fn space_sheet(&self, cx: &mut Context<Self>) -> Option<AnyElement> {
        self.travel.space?;
        let cursor = if matches!(self.gesture, Gesture::Pan { .. }) { CursorStyle::ClosedHand } else { CursorStyle::OpenHand };
        Some(
            div()
                .id("canvas-pan-sheet")
                .debug_selector(|| "canvas-pan-sheet".into())
                .absolute()
                .inset_0()
                .occlude()
                .cursor(cursor)
                .on_mouse_down(
                    MouseButton::Left,
                    cx.listener(|this, e: &MouseDownEvent, window, cx| {
                        window.focus(&this.focus, cx);
                        this.travel.space = Some(true);
                        this.gesture = Gesture::Pan { last: e.position, button: MouseButton::Left };
                        window.prevent_default();
                        cx.stop_propagation();
                        cx.notify();
                    }),
                )
                .into_any_element(),
        )
    }

    /// Starts following a drag held near an edge of the canvas.
    pub(super) fn follow_edge(&mut self, cx: &mut Context<Self>) {
        if self.travel.following.is_some() || self.edge_pull().is_none() {
            return;
        }
        self.travel.following = Some(cx.spawn(async move |this, cx| {
            let mut last = cx.background_executor().now();
            loop {
                cx.background_executor().timer(TICK * 2).await;
                let now = cx.background_executor().now();
                let step = now.saturating_duration_since(last).as_secs_f32();
                last = now;
                let going = this.update(cx, |v, cx| {
                    let Some(pull) = v.edge_pull() else {
                        v.travel.following = None;
                        return false;
                    };
                    let Some(bounds) = v.shared.bounds.get() else { return false };
                    v.viewport.pan_by(point(pull.x * -step, pull.y * -step));
                    v.drag_to(v.pointer, bounds, cx);
                    cx.notify();
                    true
                });
                if !going.unwrap_or(false) {
                    break;
                }
            }
        }));
    }

    /// The speed (screen px a second) the edges pull the view at: only while a node, a wire or a selection box is
    /// dragged near one, faster the closer (and at full speed beyond it).
    fn edge_pull(&self) -> Option<Point<Pixels>> {
        if !matches!(self.gesture, Gesture::Move(_) | Gesture::Wire(_) | Gesture::Marquee { .. }) {
            return None;
        }
        let b = self.shared.bounds.get()?;
        let zone = tk::size(tk::Size::EdgePanZone);
        let pull = |at: Pixels, lo: Pixels, hi: Pixels| {
            let (near, far) = (f32::from(at - lo), f32::from(hi - at));
            let deep = |d: f32| ((zone - d) / zone).clamp(0.0, 1.0);
            (deep(far) - deep(near)) * canvas::EDGE_PAN_SPEED
        };
        let v = point(pull(self.pointer.x, b.left(), b.right()), pull(self.pointer.y, b.top(), b.bottom()));
        (v != point(0.0, 0.0)).then(|| point(px(v.x), px(v.y)))
    }
}

#[derive(PartialEq)]
enum SpaceKey {
    AddNode,
    Nothing,
    Other,
}

/// What Space is bound to on the canvas, as the user's shortcuts have it.
fn space_means() -> SpaceKey {
    let bound = |s: &&crate::actions::Shortcut| crate::prefs::keymap::effective(s) == "space" && s.context.is_some_and(|c| c.starts_with("Canvas"));
    match crate::actions::SHORTCUTS.iter().find(bound) {
        Some(s) if s.runs(&crate::actions::OpenPalette) => SpaceKey::AddNode,
        Some(_) => SpaceKey::Other,
        None => SpaceKey::Nothing,
    }
}

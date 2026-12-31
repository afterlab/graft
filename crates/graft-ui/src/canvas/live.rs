//! Live cards at the compact level of detail. A node there is painted, not a card, and turns live
//! only on a press, which goes on to the card at once (or while a field has focus, a number is typed, a slider is dragged or its option list is open),
//! never on hover: swapping the painted rows for the card on hover shifted the content. Hover
//! adds hover states only (the border and the socket enlarge).

use gpui_kit::*;

use super::viewport::Lod;
use super::view::CanvasView;

impl CanvasView {
    /// A press on a control of a painted node arms the node: it gets its live card at the next frame, and the
    /// press goes to the real widget there ([`Self::press_on`]), so one click does what it does close up.
    pub(super) fn arm_compact(&mut self, ix: u32, press: &MouseDownEvent, cx: &mut Context<Self>) {
        if Lod::for_zoom(self.viewport.zoom) == Lod::Compact && self.pressed_live != Some(ix) {
            self.pressed_live = Some(ix);
            self.passed_on = Some((press.clone(), None));
            self.log(format_args!("live card armed node={ix}"));
            cx.notify();
        }
    }

    /// The press that armed a node, and its release when that came first, once the live card is on screen.
    pub(super) fn press_on(&mut self, window: &Window, cx: &mut Context<Self>) {
        let Some((down, up)) = self.passed_on.take() else { return };
        window.defer(cx, move |window, cx| {
            window.dispatch_event(PlatformInput::MouseDown(down), cx);
            if let Some(up) = up {
                window.dispatch_event(PlatformInput::MouseUp(up), cx);
            }
        });
    }

    /// Whether card `ix` is painted now, with no widgets of its own.
    pub(super) fn painted(&self, ix: u32) -> bool {
        Lod::for_zoom(self.viewport.zoom) == Lod::Compact && self.pressed_live != Some(ix)
    }

    /// The pointer left the armed node and no field there holds focus: it goes back to painting.
    pub(super) fn disarm_compact(&mut self, window: &Window, cx: &App) {
        if self.pressed_live.is_some() && self.hover.node != self.pressed_live && self.widgets.focused_key(window, cx).is_none() && self.actions.numbers.node().is_none() {
            self.pressed_live = None;
        }
    }
}

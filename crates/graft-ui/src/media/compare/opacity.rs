//! The onion skin's opacity: its bar, and the percentage that can be typed.

use std::rc::Rc;

use gpui_kit::*;
use graft_tokens as tk;

use super::{
    layout::Row,
    viewer::{CompareView, Drag},
};
use crate::media::widgets::label;
use crate::numeric::{self, Ask, Asked, NumberEdit, Range, Typed};
use crate::theme;

const PERCENT: Range = Range { min: 0.0, max: 100.0, step: 1.0 };

/// The percentage's field while it is typed, and the keyboard's stop at it.
pub(super) struct OpacityField {
    edit: Option<NumberEdit>,
    stop: FocusHandle,
    /// Enter or Escape closed the field: the keyboard stays at it without opening it again.
    rests: bool,
}

impl OpacityField {
    pub fn new(cx: &mut App) -> Self {
        Self { edit: None, stop: cx.focus_handle().tab_stop(true), rests: false }
    }

    #[cfg(test)]
    pub fn is_open(&self) -> bool {
        self.edit.is_some()
    }

    /// The row is gone.
    pub fn close(&mut self) {
        self.edit = None;
    }
}

impl CompareView {
    /// The opacity in percent, without the noise of its fraction.
    fn percent(&self) -> f64 {
        (f64::from(self.opacity) * 1e6).round() / 1e4
    }

    fn type_opacity(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let weak = cx.entity().downgrade();
        let asked: Asked = Rc::new(move |ask, window, cx| {
            weak.update(cx, |v, cx| v.opacity_asked(ask, window, cx)).ok();
        });
        self.typing.edit = Some(NumberEdit::open(self.percent(), PERCENT, TextAlign::Right, asked, window, cx));
        cx.notify();
    }

    fn opacity_asked(&mut self, ask: Ask, window: &mut Window, cx: &mut Context<Self>) {
        cx.notify();
        if let Ask::Step(n) = ask {
            if let Some(edit) = &self.typing.edit {
                edit.step(n, window, cx);
            }
            return;
        }
        let Some(edit) = self.typing.edit.take() else { return };
        if ask != Ask::Leave {
            self.typing.rests = true;
            window.focus(&self.typing.stop, cx);
        }
        if let Typed::Number(v) | Typed::Held(v, _) = edit.typed(cx)
            && ask != Ask::Drop
        {
            self.opacity = (v / 100.0) as f32;
        }
    }

    /// Opens the field when Tab has reached it, and closes it with its row.
    pub(super) fn follow_opacity(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.rows().contains(&Row::Opacity) {
            return self.typing.close();
        }
        if self.typing.edit.as_ref().is_some_and(|e| !e.has_focus(window, cx)) {
            self.opacity_asked(Ask::Leave, window, cx);
        }
        let here = self.typing.stop.is_focused(window);
        self.typing.rests &= here;
        if here && !self.typing.rests && self.typing.edit.is_none() {
            self.type_opacity(window, cx);
        }
    }

    pub(super) fn opacity_row(&self, window: &Window, cx: &mut Context<Self>) -> Div {
        let value = self.percent();
        let text = numeric::shown(value, PERCENT.step);
        // The bar shows the number while it is typed, as a slider on a card does.
        let at = self.typing.edit.as_ref().and_then(|e| e.draft(cx)).map_or(self.opacity, |p| (p / 100.0) as f32);
        // Room for "100" at least, so the bar keeps its length; a longer text takes its room from the bar.
        let chars = self.typing.edit.as_ref().map_or(text.chars().count(), |e| e.chars(cx));
        let width = numeric::text_width(chars.max(3));
        let place = div().id("opacity-number").relative().flex_none().w(theme::rem_of(width)).h_full().flex().items_center().justify_end();
        let place = match &self.typing.edit {
            Some(edit) => place.child(edit.element("Opacity".into(), width, tk::size(tk::Size::NodeMinWidth), cx)),
            None => place
                .group("opacity-number")
                .cursor_text()
                .child(numeric::outline(TextAlign::Right).invisible().group_hover("opacity-number", |s| s.visible()))
                .children(self.typing.stop.is_focused(window).then(|| numeric::outline(TextAlign::Right)))
                .child(div().absolute().size_0().track_focus(&self.typing.stop))
                .child(label(text, tk::ColorRole::Foreground))
                .tooltip(|window, cx| gpui_kit::component::tooltip::Tooltip::new("Click to type a number (0 to 100)").build(window, cx))
                .on_mouse_down(MouseButton::Left, |_, window, cx| {
                    window.prevent_default();
                    cx.stop_propagation();
                })
                .on_click(cx.listener(|this, _: &ClickEvent, window, cx| this.type_opacity(window, cx))),
        };
        div()
            .w_full()
            .h(theme::rem_of(Row::Opacity.height()))
            .flex()
            .items_center()
            .gap(theme::rem_space(tk::Space::S))
            .child(label("Opacity", tk::ColorRole::Muted).flex_none())
            .child(div().flex_1().child(self.bar("opacity", at, Drag::Onion, &self.bar_bounds, cx)))
            .child(label("B", tk::ColorRole::Foreground).flex_none())
            // The gap is the field's border and padding, so it never runs into the sign.
            .child(div().flex_none().flex().items_center().h_full().gap(theme::rem_space(tk::Space::Xs)).child(place).child(label("%", tk::ColorRole::Foreground)))
    }
}

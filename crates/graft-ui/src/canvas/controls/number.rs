//! The numbers of a card that are typed in place: the value beside a slider, and the number cells of a repeat-rows
//! input. At rest each is quiet text; a click, or Tab reaching it, opens its field ([`NumberEdit`]). One is open at a
//! time, and the canvas view writes what it holds (`canvas::number_edits`).

use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_graph::Scope;
use graft_tokens::{Size, Space, TypeRole};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use super::{Key, RowAct, RowActions, RowCtx, id};
use crate::canvas::events::InputTarget;
use crate::canvas::geometry;
use crate::canvas::model::WidgetKind;
use crate::numeric::{self, NumberEdit, Range};
use crate::theme::{self, StyledExt, rem_size, rem_space};

/// One number on a card: a slider's value, or the cell in a row and column of a repeat-rows input.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Spot {
    pub key: Key,
    pub cell: Option<(u16, u16)>,
}

impl Spot {
    pub fn slider(key: Key) -> Self {
        Self { key, cell: None }
    }
}

/// The open field: which number, and the input it belongs to (cards are renumbered by every edit).
pub(crate) struct Open {
    pub spot: Spot,
    pub edit: NumberEdit,
    pub workflow: u64,
    pub scope: Scope,
    pub target: InputTarget,
}

/// The number being typed, and where the keyboard stops on the way through the others.
#[derive(Default)]
pub(crate) struct Numbers {
    pub open: RefCell<Option<Open>>,
    stops: RefCell<HashMap<Spot, FocusHandle>>,
    /// The number whose field Enter or Escape closed: it keeps the keyboard's place without opening again.
    rests: Cell<Option<Spot>>,
    /// The stops whose row is gone, until the next frame.
    gone: RefCell<Vec<FocusHandle>>,
}

impl Numbers {
    pub fn is_open(&self, spot: Spot) -> bool {
        self.open.borrow().as_ref().is_some_and(|o| o.spot == spot)
    }

    #[cfg(test)]
    pub fn text(&self, cx: &App) -> Option<String> {
        self.open.borrow().as_ref().map(|o| o.edit.text(cx))
    }

    /// The card with the open field.
    pub fn node(&self) -> Option<u32> {
        self.open.borrow().as_ref().map(|o| o.spot.key.0)
    }

    /// What the open field of `spot` holds now.
    pub fn draft(&self, spot: Spot, cx: &App) -> Option<f64> {
        self.open.borrow().as_ref().filter(|o| o.spot == spot).and_then(|o| o.edit.draft(cx))
    }

    /// Where the keyboard rests, on a number or another control that no field is open for.
    pub fn rested(&self, window: &Window) -> Option<Spot> {
        self.stops.borrow().iter().find(|(_, h)| h.is_focused(window)).map(|(s, _)| *s)
    }

    pub fn stop(&self, spot: Spot, cx: &mut App) -> FocusHandle {
        self.stops.borrow_mut().entry(spot).or_insert_with(|| cx.focus_handle().tab_stop(true)).clone()
    }

    /// Leaves the keyboard's place at `spot` without opening it.
    pub fn rest(&self, spot: Spot, window: &mut Window, cx: &mut App) {
        self.rests.set(Some(spot));
        window.focus(&self.stop(spot, cx), cx);
    }

    /// The number Tab has reached, to be opened.
    pub fn reached(&self, window: &Window) -> Option<Spot> {
        let at = self.rested(window);
        if at != self.rests.get() {
            self.rests.set(None);
        }
        at.filter(|_| self.rests.get().is_none())
    }

    /// The cards have other numbers: each stop goes with its row, whose place now `row` gives.
    pub fn follow(&self, row: impl Fn(Key) -> Option<Key>) {
        let now = |spot: Spot| Some(Spot { key: row(spot.key)?, ..spot });
        for (spot, stop) in self.stops.take() {
            match now(spot) {
                Some(spot) => drop(self.stops.borrow_mut().insert(spot, stop)),
                None => self.gone.borrow_mut().push(stop),
            }
        }
        self.rests.set(self.rests.get().and_then(now));
    }

    /// Whether the keyboard was left on a row that is gone.
    pub fn left(&self, window: &Window) -> bool {
        self.gone.take().iter().any(|stop| stop.is_focused(window))
    }

    /// Other cards are on screen.
    pub fn forget(&self) {
        self.open.take();
        self.stops.borrow_mut().clear();
        self.rests.set(None);
    }
}

/// How a number's text sits in its place.
pub(super) struct Look {
    /// Design px.
    pub width: f32,
    /// The widest its field may grow.
    pub most: f32,
    pub align: TextAlign,
    pub text: SharedString,
    pub label: SharedString,
}

/// The place of one number: its field while it is open, else `rest` (the caller's quiet text, given the size).
pub(super) fn place(spot: Spot, look: Look, actions: &RowActions, window: &Window, cx: &mut App) -> Div {
    let framed = look.align == TextAlign::Left;
    let base = div().relative().when(!framed, |d| d.flex_none().w(theme::rem_of(look.width))).when(framed, |d| d.flex_1().min_w_0()).h(rem_size(Size::NodeControl)).flex().items_center().type_role_rem(TypeRole::Value);
    if let Some(open) = actions.numbers.open.borrow().as_ref().filter(|o| o.spot == spot) {
        return base.child(open.edit.element(look.label, look.width, look.most, cx));
    }
    let stop = actions.numbers.stop(spot, cx);
    let base = match look.align {
        TextAlign::Center => base.justify_center(),
        TextAlign::Left => base.px(rem_space(Space::Xs)).overflow_hidden(),
        _ => base.justify_end(),
    };
    let act = actions.act.clone();
    // Enter on a number that kept the keyboard's place opens it again.
    let base = base.on_action(move |_: &crate::actions::OpenSocket, window, cx| act(RowAct::EditNumber(spot), window, cx));
    let here = stop.is_focused(window);
    // The frame around a whole number shows it itself.
    let ring = (here && !framed).then(|| numeric::outline(look.align));
    // The keyboard's stop has no size, so a press never takes it: a press may be the start of a drag.
    base.children(ring).child(div().absolute().size_0().track_focus(&stop)).child(look.text)
}

/// The number beside a slider.
pub(super) fn slider_value(row: &RowCtx, window: &Window, cx: &mut App) -> AnyElement {
    let WidgetKind::Slider { step, limits, .. } = *row.kind else { return div().into_any_element() };
    let spot = Spot::slider(row.key);
    let span = row.width - 2.0 * geometry::row_inset();
    let value = row.value.as_f64();
    let text: SharedString = numeric::shown(value, step).into();
    let tip = tip("Click to type a number", value, &text, Range { min: limits.0, max: limits.1, step });
    let look = Look {
        width: geometry::slider_number_width(row.row, span),
        most: span,
        align: TextAlign::Right,
        text,
        label: row.row.port.label.clone(),
    };
    let act = row.actions.act.clone();
    let place = place(spot, look, row.actions, window, cx);
    if row.actions.numbers.is_open(spot) {
        return place.into_any_element();
    }
    let group = ElementId::NamedInteger("number".into(), (u64::from(row.key.0) << 16) | u64::from(row.key.1));
    let lit = SharedString::from(format!("{group}"));
    place
        .id(id("number", row.key))
        .group(lit.clone())
        .cursor_text()
        .child(numeric::outline(TextAlign::Right).invisible().group_hover(lit, |s| s.visible()))
        .tooltip(move |window, cx| crate::tip::Tooltip::new(tip.clone()).build(window, cx))
        .on_mouse_down(MouseButton::Left, |_, window, cx| {
            // The focus goes to the field the click opens.
            window.prevent_default();
            cx.stop_propagation();
        })
        .on_click(move |_, window, cx| act(RowAct::EditNumber(spot), window, cx))
        .into_any_element()
}

/// A whole number, a decimal one without a slider, or a seed, in the frame that also holds its buttons.
pub(super) fn field_value(row: &RowCtx, window: &Window, cx: &mut App) -> AnyElement {
    let spot = Spot::slider(row.key);
    let (min, max, step) = super::number_range(row.kind);
    let text = row.value.display(Some(row.kind));
    let tip = tip("Click to type a number", row.value.as_f64(), &text, Range { min, max, step });
    let look = Look { width: 0.0, most: 0.0, align: TextAlign::Left, text, label: row.row.port.label.clone() };
    let act = row.actions.act.clone();
    let place = place(spot, look, row.actions, window, cx);
    if row.actions.numbers.is_open(spot) {
        return place.into_any_element();
    }
    place
        .id(id("number", row.key))
        .cursor_text()
        .tooltip(move |window, cx| crate::tip::Tooltip::new(tip.clone()).build(window, cx))
        .on_mouse_down(MouseButton::Left, |_, window, cx| {
            window.prevent_default();
            cx.stop_propagation();
        })
        .on_click(move |_, window, cx| act(RowAct::EditNumber(spot), window, cx))
        .into_any_element()
}

/// "Click to type a number (0 to 1)", with the whole number first where the card shows fewer digits.
pub(super) fn tip(what: &str, value: f64, text: &str, range: Range) -> SharedString {
    let whole = text.parse::<f64>().is_ok_and(|s| (s - value).abs() <= range.step.abs() * 1e-6);
    let exact = if whole { String::new() } else { format!("{value}. ") };
    let range = range.words().map(|w| format!(" ({w})")).unwrap_or_default();
    format!("{exact}{what}{range}").into()
}

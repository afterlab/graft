//! Numbers typed on the cards: opening the field of a slider's number or of a row's number cell, and writing what
//! it holds as one edit. Nothing is written unless somebody typed; what was typed is kept exactly, held only by the
//! input's limits.

use gpui_kit::*;

use super::controls::number::{Open, Spot};
use super::controls::{Key, repeat_rows};
use super::model::{InputRow, Value, WidgetKind};
use super::view::CanvasView;
use super::viewport::Lod;
use crate::numeric::{Ask, Asked, NumberEdit, Range, Typed};
use graft_graph::Input;
use graft_types::{NodeId, PortName};
use std::rc::Rc;

/// One number as its field needs it.
struct Number {
    /// What the card shows.
    value: f64,
    range: Range,
    label: SharedString,
}

impl CanvasView {
    fn input_row(&self, key: Key) -> Option<InputRow> {
        self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).filter(|r| super::rows::captioned(r)).cloned()
    }

    fn number(&self, spot: Spot) -> Option<Number> {
        let row = self.input_row(spot.key)?;
        match (row.widget.as_ref()?, spot.cell) {
            (WidgetKind::Slider { step, limits, .. }, None) => {
                Some(Number { value: row.value.as_f64(), range: Range { min: limits.0, max: limits.1, step: *step }, label: row.port.label.clone() })
            }
            (kind @ WidgetKind::Rows { .. }, Some(cell)) => {
                let Value::Text(text) = &row.value else { return None };
                let (value, range, label) = repeat_rows::number_at(text, kind, cell)?;
                Some(Number { value, range, label })
            }
            _ => None,
        }
    }

    /// Opens the field of a number, its whole text selected.
    pub(super) fn edit_number(&mut self, spot: Spot, window: &mut Window, cx: &mut Context<Self>) {
        self.leave_number(window, cx);
        let (Some(number), Some(target)) = (self.number(spot), self.target_of(spot.key)) else { return };
        self.end_coalescing();
        let weak = cx.entity().downgrade();
        let asked: Asked = Rc::new(move |ask, window, cx| {
            weak.update(cx, |v, cx| v.number_asked(ask, window, cx)).ok();
        });
        let align = if spot.cell.is_some() { TextAlign::Center } else { TextAlign::Right };
        self.log(format_args!("number open {}.{}", target.node, target.port));
        let edit = NumberEdit::open(number.value, number.range, align, asked, window, cx);
        let open = Open { spot, edit, workflow: self.editor.uid(), scope: self.editor.scope().clone(), target };
        *self.actions.numbers.open.borrow_mut() = Some(open);
        cx.notify();
    }

    /// The open field asks to step, or closes with or without what was typed.
    fn number_asked(&mut self, ask: Ask, window: &mut Window, cx: &mut Context<Self>) {
        let numbers = self.actions.numbers.clone();
        if let Ask::Step(n) = ask {
            if let Some(open) = numbers.open.borrow().as_ref() {
                open.edit.step(n, window, cx);
            }
            return;
        }
        let Some(open) = numbers.open.take() else { return };
        cx.notify();
        if ask != Ask::Leave {
            // The place in the row of fields is kept, with the canvas's own keys working. A painted card has none.
            match Lod::for_zoom(self.viewport.zoom) {
                Lod::Full => numbers.rest(open.spot, window, cx),
                _ => window.focus(&self.focus, cx),
            }
        }
        let typed = open.edit.typed(cx);
        if ask != Ask::Drop && open.workflow == self.editor.uid() && open.scope == *self.editor.scope() {
            self.write_number(&open, typed, cx);
        }
    }

    /// Keeps what was typed in an open field and closes it.
    pub(super) fn leave_number(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.number_asked(Ask::Leave, window, cx);
    }

    /// [`Self::leave_number`] where no window is at hand: the workflow leaves the screen.
    pub(super) fn keep_number(&mut self, cx: &mut Context<Self>) {
        let Some(open) = self.actions.numbers.open.take() else { return };
        let typed = open.edit.typed(cx);
        if open.workflow == self.editor.uid() && open.scope == *self.editor.scope() {
            self.write_number(&open, typed, cx);
        }
    }

    fn write_number(&mut self, open: &Open, typed: Typed, cx: &mut Context<Self>) {
        let Some(spot) = self.key_of(&open.target).map(|key| Spot { key, ..open.spot }) else { return };
        let Some(number) = self.number(spot) else { return };
        let label = &number.label;
        let value = match typed {
            Typed::Untouched => return,
            Typed::Unreadable(text) => {
                let kept = crate::numeric::shown(number.value, number.range.step);
                return self.notice(format!("“{text}” is not a number: {label} stays {kept}"));
            }
            Typed::Number(v) => v,
            Typed::Held(v, limit) => {
                self.notice(format!("{limit} for {label}: the number was held there"));
                v
            }
        };
        // The document's own constant decides: a value outside the limits shows as the limit.
        let held = match spot.cell {
            Some(_) => Some(number.value),
            None => self.constant_number(spot.key),
        };
        if held == Some(value) {
            return;
        }
        let next = match spot.cell {
            None => Value::Float(value),
            Some(cell) => {
                let Some(InputRow { widget: Some(kind), value: Value::Text(text), .. }) = self.input_row(spot.key) else { return };
                let Some(text) = repeat_rows::with_number(&text, &kind, cell, value) else { return };
                Value::Text(text.into())
            }
        };
        self.end_coalescing();
        self.commit_value(spot.key, next, false, cx);
    }

    /// Every number on the cards of this scope that can be typed.
    #[cfg(test)]
    pub(super) fn number_spots(&self) -> Vec<Spot> {
        let graph = self.shared.graph.borrow();
        let keys: Vec<Key> = graph.nodes.iter().enumerate().flat_map(|(n, node)| (0..node.inputs.len()).map(move |i| (n as u32, i as u16))).collect();
        drop(graph);
        let cells = |key| std::iter::once(None).chain((0..4).flat_map(|r| (0..8).map(move |c| Some((r, c))))).map(move |cell| Spot { key, cell });
        keys.into_iter().flat_map(cells).filter(|s| self.number(*s).is_some()).collect()
    }

    /// The number the document holds for an input, or its default.
    fn constant_number(&self, key: Key) -> Option<f64> {
        let row = self.input_row(key)?;
        let target = self.target_of(key)?;
        let doc = self.editor.doc();
        match doc.node(self.editor.scope(), &NodeId::new(target.node.as_ref()))?.inputs.get(&PortName::new(target.port.as_ref())) {
            Some(Input::Const { value }) if !value.is_null() => value.as_f64(),
            _ => (!row.empty).then(|| row.value.as_f64()),
        }
    }

    /// Keeps the open field at its number after the cards changed, and opens the number Tab has reached.
    pub(super) fn follow_number(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let numbers = self.actions.numbers.clone();
        if numbers.open.borrow().as_ref().is_some_and(|o| !o.edit.has_focus(window, cx)) {
            self.leave_number(window, cx);
        }
        let open = numbers.open.borrow().as_ref().map(|o| (o.spot, o.workflow == self.editor.uid() && o.scope == *self.editor.scope(), o.target.clone()));
        if let Some((spot, here, target)) = open {
            let spot = self.key_of(&target).filter(|_| here).map(|key| Spot { key, ..spot });
            match spot.and_then(|s| Some((s, self.number(s)?))) {
                Some((spot, number)) => {
                    if let Some(open) = numbers.open.borrow_mut().as_mut() {
                        open.spot = spot;
                        open.edit.follow(number.value, window, cx);
                    }
                }
                None => {
                    numbers.open.take();
                }
            }
            return;
        }
        if let Some(spot) = numbers.reached(window) {
            self.edit_number(spot, window, cx);
        }
    }

    /// Up and Down in a number or seed field: one step, ten with Shift, as part of the typing visit.
    pub(super) fn number_key(&mut self, e: &KeystrokeEvent, window: &mut Window, cx: &mut Context<Self>) {
        let m = e.keystroke.modifiers;
        let up = match e.keystroke.key.as_str() {
            "up" => 1.0,
            "down" => -1.0,
            _ => return,
        };
        if m.control || m.alt || m.platform {
            return;
        }
        let Some(key) = self.widgets.focused_key(window, cx) else { return };
        let Some(row) = self.input_row(key) else { return };
        let Some(kind) = row.widget.filter(|k| matches!(k, WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. })) else { return };
        let next = super::controls::stepped(&kind, &row.value, if m.shift { 10.0 * up } else { up });
        self.widgets.type_text(key, next.display(Some(&kind)).to_string(), window, cx);
        cx.stop_propagation();
        cx.notify();
    }
}

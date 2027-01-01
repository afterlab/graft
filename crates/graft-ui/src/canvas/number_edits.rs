//! Numbers typed on the cards: opening the field of a slider's number, a whole number, a seed or a row's number cell, and writing what
//! it holds as one edit. Nothing is written unless somebody typed; what was typed is kept exactly, held only by the
//! input's limits.

use gpui_kit::*;

use super::controls::number::{Open, Spot};
use super::controls::{Key, number_range, repeat_rows};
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
    /// Only whole numbers go in.
    whole: bool,
}

impl CanvasView {
    pub(super) fn input_row(&self, key: Key) -> Option<InputRow> {
        self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).filter(|r| super::rows::captioned(r)).cloned()
    }

    fn number(&self, spot: Spot) -> Option<Number> {
        let row = self.input_row(spot.key)?;
        match (row.widget.as_ref()?, spot.cell) {
            // The kit's controls (a development reference) type whole numbers in fields of their own.
            (WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. }, None) if self.options.widgets == super::controls::WidgetSet::Kit => None,
            (kind @ (WidgetKind::Slider { .. } | WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. }), None) => {
                let (min, max, step) = number_range(kind);
                let whole = !matches!(kind, WidgetKind::Slider { .. } | WidgetKind::Number { integer: false, .. });
                Some(Number { value: row.value.as_f64(), range: Range { min, max, step }, label: row.port.label.clone(), whole })
            }
            (kind @ WidgetKind::Rows { .. }, Some(cell)) => {
                let Value::Text(text) = &row.value else { return None };
                let (value, range, label) = repeat_rows::number_at(text, kind, cell)?;
                Some(Number { value, range, label, whole: false })
            }
            _ => None,
        }
    }

    pub(super) fn is_number(&self, spot: Spot) -> bool {
        self.number(spot).is_some()
    }

    /// The number cells of a repeat-rows input, row by row.
    pub(super) fn cells_of(&self, key: Key) -> Vec<Spot> {
        let Some(InputRow { widget: Some(WidgetKind::Rows { columns, .. }), value: Value::Text(text), .. }) = self.input_row(key) else { return Vec::new() };
        let rows = serde_json::from_str::<Vec<serde_json::Value>>(&text).map_or(0, |r| r.len());
        let cells = (0..rows as u16).flat_map(|r| (0..columns.len() as u16).map(move |c| Spot { key, cell: Some((r, c)) }));
        cells.filter(|s| self.is_number(*s)).collect()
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
        let slider = self.input_row(spot.key).is_some_and(|r| matches!(r.widget, Some(WidgetKind::Slider { .. })));
        let align = match spot.cell {
            Some(_) => TextAlign::Center,
            None if slider => TextAlign::Right,
            None => TextAlign::Left,
        };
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
            Typed::Number(v) if number.whole && v.fract() != 0.0 => {
                let kept = crate::numeric::shown(number.value, number.range.step);
                return self.notice(format!("{label} takes whole numbers: it stays {kept}, not {v}"));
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
            None if number.whole => Value::Int(value as i64),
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
            Some(Input::Const { value }) if !value.is_null() => value.get("value").unwrap_or(value).as_f64(),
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
}

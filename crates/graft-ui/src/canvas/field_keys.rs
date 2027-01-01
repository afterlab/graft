//! The keyboard in the fields of a card. Enter goes into the selected node, Tab and Shift+Tab go round its fields, and
//! Escape gives the canvas its keys back with the node selected (an open list or number closes first). Controls
//! without a text (a switch, a list, a model) are stops too: Enter or Space presses them.

use gpui_kit::*;
use graft_graph::{Item, SelectOp};
use graft_tokens::zoom;
use graft_types::NodeId;

use super::controls::number::Spot;
use super::controls::{Key, rich};
use super::geometry;
use super::model::{CanvasNode, MediaSpec, Value, WidgetKind};
use super::rows;
use super::view::CanvasView;

/// A stop of the keyboard on a card.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Field {
    /// A text with a cursor.
    Text(Key),
    /// A number, or a control that is pressed.
    Spot(Spot),
}

impl Field {
    pub(super) fn key(self) -> Key {
        match self {
            Field::Text(key) | Field::Spot(Spot { key, .. }) => key,
        }
    }
}

/// Whether a control is pressed, not typed into.
pub(super) fn pressed(kind: &WidgetKind) -> bool {
    matches!(kind, WidgetKind::Toggle | WidgetKind::Select { .. } | WidgetKind::Model { .. } | WidgetKind::Mask { .. })
}

/// The inputs of a card with a control the keyboard can use, from top to bottom.
fn rows_of(node: &CanvasNode) -> Vec<usize> {
    let shown_below = |i: usize| matches!(&node.media, Some(MediaSpec::Loader { input, .. }) if *input == i);
    let mut rows: Vec<usize> = (0..node.inputs.len()).filter(|i| geometry::input_visible(node, *i) && rows::captioned(&node.inputs[*i]) && !shown_below(*i)).collect();
    rows.sort_by(|a, b| node.slots.inputs[*a].map_or(0.0, |s| s.top).total_cmp(&node.slots.inputs[*b].map_or(0.0, |s| s.top)));
    rows
}

impl CanvasView {
    /// The stops of the keyboard on card `ix`, in order.
    pub(super) fn fields_of(&self, ix: u32) -> Vec<Field> {
        let rows: Vec<(Key, WidgetKind)> = {
            let graph = self.shared.graph.borrow();
            let Some(node) = graph.nodes.get(ix as usize).filter(|n| !n.collapsed) else { return Vec::new() };
            rows_of(node).into_iter().filter_map(|i| Some(((ix, i as u16), node.inputs[i].widget.clone()?))).collect()
        };
        let mut fields = Vec::new();
        for (key, kind) in rows {
            match kind {
                WidgetKind::Slider { .. } | WidgetKind::Number { .. } | WidgetKind::Seed | WidgetKind::Crop { .. } => fields.push(Field::Spot(Spot::slider(key))),
                WidgetKind::Rows { .. } => fields.extend(self.cells_of(key).into_iter().map(Field::Spot)),
                WidgetKind::Asset { .. } => fields.extend(self.name_stops(key).into_iter().map(Field::Spot)),
                WidgetKind::Curve { .. } | WidgetKind::Pose { .. } | WidgetKind::Fields => {}
                kind if pressed(&kind) => fields.push(Field::Spot(Spot::slider(key))),
                _ => {
                    fields.push(Field::Text(key));
                    fields.extend(self.name_stops(key).into_iter().map(Field::Spot));
                }
            }
        }
        fields
    }

    /// The field that has the keyboard.
    pub(super) fn field_at(&self, window: &Window, cx: &App) -> Option<Field> {
        let numbers = &self.actions.numbers;
        let open = numbers.open.borrow().as_ref().map(|o| o.spot);
        self.widgets.focused_key(window, cx).map(Field::Text).or_else(|| open.or_else(|| numbers.rested(window)).map(Field::Spot))
    }

    /// Every keystroke of the window comes by here before anything else sees it.
    pub(super) fn field_key(&mut self, e: &KeystrokeEvent, window: &mut Window, cx: &mut Context<Self>) {
        if self.has_card() {
            self.shut_card();
            cx.notify();
        }
        let m = e.keystroke.modifiers;
        let key = e.keystroke.key.as_str();
        // A cut is an undo step of its own.
        if key == "x" && m.secondary(cx) && self.widgets.focused_key(window, cx).is_some() {
            self.actions.step.set(true);
        }
        if m.control || m.alt || m.platform || m.function || !matches!(key, "escape" | "tab" | "enter" | "space") || rich::completing(cx) {
            return;
        }
        if key == "space" && !m.shift && self.hold_space(window, cx) {
            cx.stop_propagation();
            return;
        }
        if self.panel_key_press(key, m.shift, window, cx) {
            return cx.stop_propagation();
        }
        let at = self.field_at(window, cx);
        let done = match (key, at) {
            // The open field of a number closes by itself.
            ("escape", Some(field)) if self.actions.numbers.open.borrow().is_none() => {
                self.leave_field(field.key().0, window, cx);
                true
            }
            ("tab", Some(field)) => self.next_field(field, m.shift, window, cx),
            ("tab", None) if self.focus.is_focused(window) => self.enter_node(m.shift, window, cx),
            ("enter" | "space", Some(Field::Spot(spot))) if !m.shift => self.press_name(spot, window, cx) || self.press_control(spot.key, window, cx),
            _ => false,
        };
        if done {
            cx.stop_propagation();
        }
    }

    /// Undo and Redo while a text on a card is edited.
    pub(super) fn field_undo(&mut self, undo: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.widgets.focused_key(window, cx).is_none() && self.panel_focus(window, cx).is_none() {
            return;
        }
        self.sync_widgets(window, cx);
        if undo { self.undo(cx) } else { self.redo(cx) }
        cx.stop_propagation();
    }

    /// Keeps what was typed and gives the canvas its keys back, with the node selected.
    fn leave_field(&mut self, ix: u32, window: &mut Window, cx: &mut Context<Self>) {
        self.sync_widgets(window, cx);
        window.focus(&self.focus, cx);
        let id = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| NodeId::new(n.id.as_ref()));
        if let Some(id) = id {
            self.select(SelectOp::Set(vec![Item::Node(self.editor.scope().clone(), id)]), cx);
        }
        cx.notify();
    }

    /// Into the one selected node: its first field, or its last. False when there is none.
    pub(super) fn enter_node(&mut self, last: bool, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let [id] = &self.selected_nodes()[..] else { return false };
        let ix = self.shared.graph.borrow().find(id.as_str());
        let fields = ix.map(|ix| self.fields_of(ix)).unwrap_or_default();
        let to = if last { fields.last() } else { fields.first() };
        let Some(&to) = to else { return false };
        self.go_to_field(to, window, cx);
        true
    }

    fn next_field(&mut self, at: Field, back: bool, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if let Field::Text(key) = at
            && self.widgets.step_in_form(key, back, window, cx)
        {
            return true;
        }
        let fields = self.fields_of(at.key().0);
        let Some(here) = fields.iter().position(|f| *f == at) else { return false };
        let by = if back { fields.len() - 1 } else { 1 };
        self.go_to_field(fields[(here + by) % fields.len()], window, cx);
        true
    }

    fn go_to_field(&mut self, field: Field, window: &mut Window, cx: &mut Context<Self>) {
        self.show_row(field.key());
        match field {
            Field::Text(key) => self.go_to_text(key, window, cx),
            Field::Spot(spot) if self.is_number(spot) => self.edit_number(spot, window, cx),
            Field::Spot(spot) => {
                self.leave_number(window, cx);
                self.actions.numbers.clone().rest(spot, window, cx);
            }
        }
        cx.notify();
    }

    /// The cursor into the text of a row, wherever the view is.
    pub(super) fn go_to_text(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) {
        self.leave_number(window, cx);
        let row = self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].clone();
        if let Some(kind) = &row.widget {
            self.widgets.ensure(key, self.options.widgets, kind, &row.value, window, cx);
        }
        self.widgets.focus(key, window, cx);
        cx.notify();
    }

    /// Brings a row on screen, close enough that its card has real controls.
    fn show_row(&mut self, key: Key) {
        let Some(canvas) = self.shared.bounds.get() else { return };
        let row = {
            let graph = self.shared.graph.borrow();
            geometry::control_rect(&graph.nodes[key.0 as usize], key.1 as usize)
        };
        let near = self.viewport.zoom >= zoom::LOD_FULL;
        let r = self.viewport.rect_to_screen(row, canvas);
        let seen = r.left() >= canvas.left() && r.right() <= canvas.right() && r.top() >= canvas.top() && r.bottom() <= canvas.bottom();
        if !near {
            self.viewport.zoom = 1.0;
        }
        if !near || !seen {
            self.viewport.center = row.center();
        }
    }

    /// Enter or Space on a control without a text. False when the row has none.
    fn press_control(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let row = self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).cloned();
        let Some((kind, value)) = row.and_then(|r| Some((r.widget?, r.value))) else { return false };
        match kind {
            WidgetKind::Toggle => {
                let on = value == Value::Bool(true);
                self.set_value(key, Value::Bool(!on), window, cx);
            }
            WidgetKind::Select { .. } => self.toggle_menu(key, window, cx),
            WidgetKind::Model { .. } => self.row_act(super::controls::RowAct::PickModel(key), window, cx),
            WidgetKind::Mask { .. } => self.row_act(super::controls::RowAct::PaintMask(key), window, cx),
            _ => return false,
        }
        true
    }

    /// Alt+Left and Alt+Right: selects and shows the node this one's first wire comes from, or goes to.
    pub(super) fn go_along_wire(&mut self, after: bool, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        let next = {
            let graph = self.shared.graph.borrow();
            let here = ids.first().and_then(|id| graph.find(id.as_str()));
            here.and_then(|here| {
                let ends = graph.wires.iter().map(|w| if after { (w.from, w.to) } else { (w.to, w.from) });
                let next = ends.filter(|(near, far)| near.0 == here && !super::project::is_fixed(&graph.nodes[far.0 as usize].id)).min();
                next.map(|(_, far)| NodeId::new(graph.nodes[far.0 as usize].id.as_ref()))
            })
        };
        match next {
            Some(id) => self.show_node(&id, cx),
            None if ids.is_empty() => self.notice("Select a node first"),
            None => self.notice(if after { "No node takes this one's outputs" } else { "No node is wired into this one" }),
        }
        cx.notify();
    }
}

//! The option list a rem select trigger opens: the shared list (`crate::pick_list`) under the trigger, at the
//! window's own type scale, so it reads at every zoom. The canvas view owns it ([`Menu`]): it closes on a pick,
//! Escape, a press outside it or any pan or zoom.

use gpui_kit::*;
use std::rc::Rc;

use super::controls::Key;
use super::controls::number::Spot;
use super::geometry;
use super::model::{SeedMode, Value, WidgetKind};
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::pick_list::{Item, PickList};

/// An open option list: the row it belongs to and the view it opened in (any pan or zoom closes it).
pub struct Menu {
    pub key: Key,
    pub viewport: Viewport,
    pub list: Entity<PickList>,
    /// The keyboard opened it: it goes back to the control.
    from_keys: bool,
}

impl CanvasView {
    /// Open the option list of a select row, or close it when it is already open.
    pub(super) fn toggle_menu(&mut self, key: Key, window: &mut Window, cx: &mut Context<Self>) {
        let from_keys = self.actions.numbers.rested(window) == Some(Spot::slider(key));
        let was = self.menu.as_ref().map(|m| m.key);
        self.close_menu(window, cx);
        if was == Some(key) {
            return;
        }
        if self.is_variable_row(key) {
            self.refresh_variables(cx);
        }
        let (Some(canvas), Some(options)) = (self.shared.bounds.get(), self.select_options(key)) else { return };
        let current = self.menu_current(key);
        let items = options.iter().enumerate().map(|(i, label)| Item::new(label.clone()).on(Some(i) == current)).collect();
        let title = self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].port.label.clone();
        let view = cx.entity().downgrade();
        let list = PickList::open(title.to_string(), items, self.trigger_bounds(key, canvas), window, cx, move |row, window, cx| {
            view.update(cx, |v, cx| v.menu_done(key, row, window, cx)).ok();
        });
        self.log(format_args!("menu open {}.{} items={}", key.0, key.1, options.len()));
        self.menu = Some(Menu { key, viewport: self.viewport, list, from_keys });
        self.actions.menu_open.set(Some(key));
        cx.notify();
    }

    pub(super) fn close_menu(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if let Some(menu) = self.menu.take() {
            self.actions.menu_open.set(None);
            if menu.list.read(cx).has_focus(window, cx) {
                if menu.from_keys {
                    self.actions.numbers.clone().rest(Spot::slider(menu.key), window, cx);
                } else {
                    window.focus(&self.focus, cx);
                }
            }
            cx.notify();
        }
    }

    /// The list closed itself: `row` was picked, or nothing.
    fn menu_done(&mut self, key: Key, row: Option<usize>, window: &mut Window, cx: &mut Context<Self>) {
        // Closed by a pan, or another list opened since.
        if self.menu.as_ref().is_none_or(|m| m.key != key) {
            return;
        }
        self.close_menu(window, cx);
        let Some(choice) = row else { return };
        if self.is_seed_row(key) {
            self.set_seed_mode(key, SeedMode::ALL[choice.min(SeedMode::ALL.len() - 1)], cx);
        } else if self.is_variable_row(key) {
            if let Some(name) = self.variable_name_at(choice) {
                self.set_value(key, Value::Text(name.into()), window, cx);
            }
        } else {
            self.set_value(key, Value::Choice(choice), window, cx);
        }
    }

    fn is_variable_row(&self, key: Key) -> bool {
        matches!(self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget, Some(WidgetKind::Variable))
    }

    fn is_seed_row(&self, key: Key) -> bool {
        matches!(self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget, Some(WidgetKind::Seed))
    }

    /// The option picked now: the select's choice or the seed's mode.
    fn menu_current(&self, key: Key) -> Option<usize> {
        let graph = self.shared.graph.borrow();
        let row = &graph.nodes[key.0 as usize].inputs[key.1 as usize];
        match (&row.widget, &row.value) {
            (Some(WidgetKind::Seed), _) => Some(row.seed_mode.index()),
            (Some(WidgetKind::Variable), Value::Text(t)) => self.actions.variables.borrow().iter().position(|v| v.name == t.as_ref()),
            (_, Value::Choice(i)) => Some(*i),
            _ => None,
        }
    }

    /// The list a row opens: a select's options, or the three seed modes.
    fn select_options(&self, key: Key) -> Option<Rc<[SharedString]>> {
        match &self.shared.graph.borrow().nodes[key.0 as usize].inputs[key.1 as usize].widget {
            Some(WidgetKind::Select { options }) => Some(options.clone()),
            Some(WidgetKind::Seed) => Some(SeedMode::ALL.iter().map(|m| SharedString::from(m.label())).collect()),
            Some(WidgetKind::Variable) => Some(self.variable_options()),
            _ => None,
        }
    }

    /// The trigger of a select row on screen.
    fn trigger_bounds(&self, key: Key, canvas: Bounds<Pixels>) -> Bounds<Pixels> {
        let graph = self.shared.graph.borrow();
        self.viewport.rect_to_screen(geometry::control_rect(&graph.nodes[key.0 as usize], key.1 as usize), canvas)
    }

    pub(super) fn menu_element(&self) -> Option<AnyElement> {
        self.menu.as_ref().map(|m| m.list.clone().into_any_element())
    }
}

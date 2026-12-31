//! The keyboard in the model picker: the search field keeps it, and Up, Down, Page Up, Page Down, Home, End and
//! Enter work the list under it.

use gpui_kit::component::input::{
    Enter, MoveDown, MoveEnd, MoveHome, MoveLeft, MovePageDown, MovePageUp, MoveRight, MoveUp,
};
use gpui_kit::*;
use graft_tokens as tk;

use crate::models::panel::{Mode, ModelsPanel};
use crate::models::view::Row;

/// Rows of the picker's list one Page Up or Page Down goes.
const PAGE: usize = 6;

impl ModelsPanel {
    /// After the list changed: the keyboard is on the file in use, else on the first one.
    pub(crate) fn light_current(&mut self) {
        let Mode::Picker { current, .. } = &self.mode else {
            return;
        };
        let at = |ix: &usize| current.as_deref() == Some(self.rows[*ix].entry.name.as_str());
        self.lit = self.visible.iter().position(at).unwrap_or(0);
        self.show_lit(ScrollStrategy::Center);
    }

    pub(crate) fn show_lit(&self, strategy: ScrollStrategy) {
        self.scroll
            .scroll_to_item(self.lit / self.picker_columns(), strategy);
    }

    /// False: the key is the search field's.
    fn picker_key(&mut self, key: &str, cx: &mut Context<Self>) -> bool {
        let Some(last) = self.visible.len().checked_sub(1) else {
            return false;
        };
        let line = self.picker_columns();
        let typed = !self.query.is_empty();
        self.lit = match key {
            "up" if self.lit >= line => self.lit - line,
            "down" if self.lit + line <= last => self.lit + line,
            "down" if self.lit / line < last / line => last,
            "up" | "down" => self.lit,
            "pageup" => self.lit.saturating_sub(PAGE * line),
            "pagedown" => (self.lit + PAGE * line).min(last),
            // With words in the field these move its cursor.
            "home" if !typed => 0,
            "end" if !typed => last,
            "left" if !typed && line > 1 => self.lit.saturating_sub(1),
            "right" if !typed && line > 1 => (self.lit + 1).min(last),
            "enter" => {
                let entry = self.rows[self.visible[self.lit.min(last)]].entry.clone();
                self.pick(&entry, cx);
                return true;
            }
            _ => return false,
        };
        self.show_lit(ScrollStrategy::Nearest);
        cx.notify();
        true
    }

    /// What every row of a picker has: its name and state for a screen reader, which goes where the keyboard goes.
    pub(crate) fn picker_row(&self, row: Stateful<Div>, ix: usize, of: &Row) -> Stateful<Div> {
        let set = match &self.mode {
            Mode::Picker { current, .. } => current.as_deref() == Some(of.entry.name.as_str()),
            Mode::Browser => false,
        };
        let row = row
            .debug_selector(move || format!("pick-file-{ix}"))
            .role(Role::ListBoxOption)
            .aria_label(SharedString::from(of.leaf.clone()))
            .aria_selected(set);
        match self.lit == ix {
            true => row.aria_active_descendant(),
            false => row,
        }
    }

    /// The fill of the row the keyboard is on.
    pub(crate) fn lit_fill(&self, ix: usize) -> Option<Hsla> {
        (self.lit == ix).then(|| crate::theme::hsla(tk::menu_highlight(false)))
    }

    fn picker_columns(&self) -> usize {
        self.columns.max(1)
    }
}

/// The panel with these keys, when it is a picker.
pub(crate) fn keys(root: Stateful<Div>, cx: &mut Context<ModelsPanel>) -> Stateful<Div> {
    macro_rules! on {
        ($root:expr, $($action:ty => $key:literal),* $(,)?) => {
            $root$(.capture_action(cx.listener(|this, _: &$action, _, cx| {
                if this.picker_key($key, cx) {
                    cx.stop_propagation();
                }
            })))*
        };
    }
    on!(root,
        MoveUp => "up", MoveDown => "down", MovePageUp => "pageup", MovePageDown => "pagedown",
        MoveHome => "home", MoveEnd => "end", MoveLeft => "left", MoveRight => "right", Enter => "enter")
}

//! The keyboard in the Models panel. Down leaves the search field for the list, where the arrow keys, Page Up, Page Down,
//! Home and End move a ring over headings and models, Enter and Space fold a heading or open a model, and Up leads
//! back. Enter in a search opens the first model found. Tab goes through the headings and buttons.
//! The picker has its own ([`super::picker::keys`]).

use gpui_kit::component::input::{Enter, MoveDown};
use gpui_kit::*;

use super::panel::{Line, ModelsEvent, ModelsPanel, Page};

/// Lines a page is.
const PAGE: usize = 8;

pub(super) fn keys(root: Stateful<Div>, cx: &mut Context<ModelsPanel>) -> Stateful<Div> {
    root.capture_action(cx.listener(|this, _: &MoveDown, window, cx| {
        if this.typing(window, cx) && this.enter_list(window, cx) {
            cx.stop_propagation();
        }
    }))
    .capture_action(cx.listener(|this, _: &Enter, window, cx| {
        if this.typing(window, cx) {
            this.take(cx);
            cx.stop_propagation();
        }
    }))
    // Only while the list itself has the keyboard: a button in it presses itself.
    .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
        let ours = this.focus.is_focused(window) && !event.keystroke.modifiers.modified();
        if ours && this.list_key(event.keystroke.key.as_str(), window, cx) {
            cx.stop_propagation();
        }
    }))
}

impl ModelsPanel {
    /// Escape: a search is cleared; then from a model's details or the Storage page back to the list; then out.
    pub(super) fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let search = self.search.clone().filter(|_| !self.query.is_empty());
        match (self.page, search) {
            (Page::List, Some(search)) => {
                search.update(cx, |s, cx| s.set_value("", window, cx));
                self.searched("", cx);
            }
            (Page::List, None) => cx.emit(ModelsEvent::Closed),
            _ => self.show_page(Page::List, cx),
        }
    }

    /// The search field holds other words.
    pub(super) fn searched(&mut self, query: &str, cx: &mut Context<Self>) {
        self.query = query.to_lowercase();
        self.cursor = None;
        self.refilter();
        if let Some(get) = super::downloads::get_view().filter(|_| !self.is_picker()) {
            get.update(cx, |g, cx| g.set_query(&self.query, cx));
        }
        cx.notify();
    }

    fn typing(&self, window: &Window, cx: &App) -> bool {
        let search = self.search.as_ref();
        search.is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
    }

    /// The lines the ring can be on.
    fn stops(&self) -> Vec<usize> {
        let lines = self.lines.iter().enumerate();
        let stops = lines.filter(|(_, l)| matches!(l, Line::Heading { .. } | Line::Model(_)));
        stops.map(|(ix, _)| ix).collect()
    }

    fn enter_list(&mut self, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let first = self.stops().first().copied();
        let Some(first) = first.filter(|_| self.page == Page::List) else {
            return false;
        };
        window.focus(&self.focus, cx);
        self.ring(first, cx);
        true
    }

    fn list_key(&mut self, key: &str, window: &mut Window, cx: &mut Context<Self>) -> bool {
        let stops = self.stops();
        let Some(last) = stops
            .len()
            .checked_sub(1)
            .filter(|_| self.page == Page::List)
        else {
            return false;
        };
        let at = self.cursor.and_then(|c| stops.iter().position(|s| *s == c));
        let to = match (key, at) {
            ("enter" | "space", _) => {
                self.take(cx);
                return true;
            }
            // Above the first one is the search field.
            ("up", None | Some(0)) => {
                self.cursor = None;
                if let Some(search) = &self.search {
                    window.focus(&search.read(cx).focus_handle(cx), cx);
                }
                cx.notify();
                return true;
            }
            ("up", Some(at)) => at - 1,
            ("pageup", at) => at.unwrap_or(0).saturating_sub(PAGE),
            ("down", at) => at.map_or(0, |at| at + 1).min(last),
            ("pagedown", at) => (at.unwrap_or(0) + PAGE).min(last),
            ("home", _) => 0,
            ("end", _) => last,
            _ => return false,
        };
        self.ring(stops[to], cx);
        true
    }

    fn ring(&mut self, at: usize, cx: &mut Context<Self>) {
        self.cursor = Some(at);
        self.list.scroll_to_reveal_item(at);
        cx.notify();
    }

    /// What the ring is on; in a search without a ring, the first model found.
    fn take(&mut self, cx: &mut Context<Self>) {
        if self.page != Page::List {
            return;
        }
        let first = || self.lines.iter().position(|l| matches!(l, Line::Model(_)));
        let searching = !self.query.trim().is_empty();
        let at = self.cursor.or_else(|| first().filter(|_| searching));
        match at.and_then(|at| self.lines.get(at)).cloned() {
            Some(Line::Heading { fold, .. }) => self.toggle(fold, cx),
            Some(Line::Model(ix)) => {
                if let Some(row) = self.rows.get(ix) {
                    self.open(row.entry.path.clone(), cx);
                }
            }
            _ => {}
        }
    }
}

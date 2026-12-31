//! The keyboard in the Models panel and the picker. In the panel Down leaves the search field for the list, where the arrow
//! keys, Home and End move a ring over headings and models, Return and Space fold a heading or open a model, and Up
//! leads back. In the picker the search field keeps the keyboard: the arrow keys move the ring, Return takes the model.
//! Escape clears a search first. Tab goes through the headings and buttons.

use gpui_kit::component::input::{
    Enter, Escape, MoveDown, MoveEnd, MoveHome, MoveLeft, MovePageDown, MovePageUp, MoveRight,
    MoveUp,
};
use gpui_kit::*;

use super::panel::{Line, ModelsPanel, Page};
use super::picker::lora;

/// Rows a page is.
const PAGE: isize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Go {
    By(isize),
    First,
    Last,
}

impl Go {
    fn of(key: &str) -> Option<Self> {
        Some(match key {
            "up" => Self::By(-1),
            "down" => Self::By(1),
            "pageup" => Self::By(-PAGE),
            "pagedown" => Self::By(PAGE),
            "home" => Self::First,
            "end" => Self::Last,
            _ => return None,
        })
    }

    /// The place among `count` ones; from none the first step is onto the first.
    fn from(self, at: Option<usize>, count: usize) -> usize {
        let last = count.saturating_sub(1);
        match (self, at) {
            (Self::First, _) | (Self::By(_), None) => 0,
            (Self::Last, _) => last,
            (Self::By(by), Some(at)) => at.saturating_add_signed(by).min(last),
        }
    }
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
            (Page::List, None) => cx.emit(super::panel::ModelsEvent::Closed),
            _ => self.show_page(Page::List, cx),
        }
    }

    /// The keys the search field would take for itself.
    pub(super) fn with_keys(root: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        fn go<A: Action>(
            root: Stateful<Div>,
            to: Go,
            cx: &mut Context<ModelsPanel>,
        ) -> Stateful<Div> {
            root.capture_action(cx.listener(move |this, _: &A, window, cx| {
                if this.typing(window, cx) && this.go(to, window, cx) {
                    cx.stop_propagation();
                }
            }))
        }
        let root = go::<MoveUp>(root, Go::By(-1), cx);
        let root = go::<MoveDown>(root, Go::By(1), cx);
        let root = go::<MovePageUp>(root, Go::By(-PAGE), cx);
        let root = go::<MovePageDown>(root, Go::By(PAGE), cx);
        let root = go::<MoveHome>(root, Go::First, cx);
        let root = go::<MoveEnd>(root, Go::Last, cx);
        root.capture_action(cx.listener(|this, _: &MoveLeft, window, cx| {
            if this.typing(window, cx) && this.across(-1, cx) {
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &MoveRight, window, cx| {
            if this.typing(window, cx) && this.across(1, cx) {
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &Enter, window, cx| {
            if this.typing(window, cx) {
                this.take(cx);
                cx.stop_propagation();
            }
        }))
        .capture_action(cx.listener(|this, _: &Escape, window, cx| {
            this.escape(window, cx);
            cx.stop_propagation();
        }))
        .capture_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
            if event.keystroke.key == "escape" {
                this.escape(window, cx);
                cx.stop_propagation();
            }
        }))
        // The list itself has the keyboard: a button in it presses itself.
        .on_key_down(cx.listener(|this, event: &KeyDownEvent, window, cx| {
            if !this.focus.is_focused(window) || event.keystroke.modifiers.modified() {
                return;
            }
            let key = event.keystroke.key.as_str();
            let done = match (Go::of(key), key) {
                (Some(to), _) => this.go(to, window, cx),
                (None, "enter" | "space") => {
                    this.take(cx);
                    true
                }
                _ => false,
            };
            if done {
                cx.stop_propagation();
            }
        }))
    }

    fn typing(&self, window: &Window, cx: &App) -> bool {
        let search = self.search.as_ref();
        search.is_some_and(|s| s.read(cx).focus_handle(cx).is_focused(window))
    }

    /// Where the ring can be: headings and models of the panel's list, every model of the picker.
    fn stops(&self) -> Vec<usize> {
        if self.is_picker() {
            return (0..self.visible.len()).collect();
        }
        let lines = self.lines.iter().enumerate();
        let stops = lines.filter(|(_, l)| matches!(l, Line::Heading { .. } | Line::Model(_)));
        stops.map(|(ix, _)| ix).collect()
    }

    /// Moves the ring. `false`: the key is the search field's.
    pub(super) fn go(&mut self, to: Go, window: &mut Window, cx: &mut Context<Self>) -> bool {
        if self.page != Page::List {
            return false;
        }
        let typing = self.typing(window, cx);
        // In a text Home and End are the text's.
        if typing && !self.query.is_empty() && matches!(to, Go::First | Go::Last) {
            return false;
        }
        let stops = self.stops();
        if stops.is_empty() {
            return false;
        }
        let at = self.cursor.and_then(|c| stops.iter().position(|s| *s == c));
        if self.is_picker() {
            let to = match to {
                Go::By(by) if lora::in_grid(self, cx) => Go::By(by * lora::GRID_COLUMNS as isize),
                to => to,
            };
            self.ring(stops[to.from(at, stops.len())], cx);
            return true;
        }
        match (typing, to) {
            (true, Go::By(by)) if by > 0 => {
                window.focus(&self.focus, cx);
                self.ring(stops[0], cx);
            }
            (true, _) => return false,
            // Above the first one is the search field.
            (false, Go::By(by)) if by < 0 && at.unwrap_or(0) == 0 => {
                self.cursor = None;
                if let Some(search) = &self.search {
                    window.focus(&search.read(cx).focus_handle(cx), cx);
                }
                cx.notify();
            }
            (false, to) => self.ring(stops[to.from(at, stops.len())], cx),
        }
        true
    }

    /// Left and Right in the grid of LoRAs, while nothing is typed.
    fn across(&mut self, by: isize, cx: &mut Context<Self>) -> bool {
        if !self.query.is_empty() || self.visible.is_empty() || !lora::in_grid(self, cx) {
            return false;
        }
        let to = Go::By(by).from(self.cursor, self.visible.len());
        self.ring(to, cx);
        true
    }

    fn ring(&mut self, at: usize, cx: &mut Context<Self>) {
        self.cursor = Some(at);
        match self.is_picker() {
            true => {
                let line = match lora::in_grid(self, cx) {
                    true => at / lora::GRID_COLUMNS,
                    false => at,
                };
                self.scroll.scroll_to_item(line, ScrollStrategy::Nearest);
            }
            false => self.list.scroll_to_reveal_item(at),
        }
        cx.notify();
    }

    /// Return and Space: what the ring is on. In a search without a ring, the first model found.
    pub(super) fn take(&mut self, cx: &mut Context<Self>) {
        if self.is_picker() {
            let row = self.visible.get(self.cursor.unwrap_or(0));
            if let Some(entry) = row.map(|ix| self.rows[*ix].entry.clone()) {
                self.pick(&entry, cx);
            }
            return;
        }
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

    /// The search field holds other words.
    pub(super) fn searched(&mut self, query: &str, cx: &mut Context<Self>) {
        self.query = query.to_lowercase();
        self.refilter();
        self.cursor = self.is_picker().then_some(0);
        self.scroll.scroll_to_item(0, ScrollStrategy::Top);
        if let Some(get) = super::downloads::get_view().filter(|_| !self.is_picker()) {
            get.update(cx, |g, cx| g.set_query(&self.query, cx));
        }
        cx.notify();
    }
}

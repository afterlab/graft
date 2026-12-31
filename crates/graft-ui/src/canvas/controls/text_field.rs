//! A field with text that is being written: of one line or of several. What prompts do with either (completions, the colours
//! of names, weights) goes through [`TextField`].

use gpui_kit::base::input::TextDecoration;
use gpui_kit::component::input::{InputState, TextareaState};
use gpui_kit::*;
use std::ops::Range;

#[derive(Clone)]
pub enum TextField {
    Line(Entity<InputState>),
    Area(Entity<TextareaState>),
}

/// The same, not kept alive.
#[derive(Clone)]
pub enum WeakField {
    Line(WeakEntity<InputState>),
    Area(WeakEntity<TextareaState>),
}

macro_rules! read {
    ($field:expr, $cx:expr, $s:ident => $do:expr) => {
        match $field {
            TextField::Line(e) => {
                let $s = e.read($cx);
                $do
            }
            TextField::Area(e) => {
                let $s = e.read($cx);
                $do
            }
        }
    };
}

macro_rules! change {
    ($field:expr, $cx:ident, $s:ident => $do:expr) => {
        match $field {
            TextField::Line(e) => e.update($cx, |$s, $cx| $do),
            TextField::Area(e) => e.update($cx, |$s, $cx| $do),
        }
    };
}

impl TextField {
    pub fn id(&self) -> EntityId {
        match self {
            Self::Line(e) => e.entity_id(),
            Self::Area(e) => e.entity_id(),
        }
    }

    pub fn downgrade(&self) -> WeakField {
        match self {
            Self::Line(e) => WeakField::Line(e.downgrade()),
            Self::Area(e) => WeakField::Area(e.downgrade()),
        }
    }

    pub fn text(&self, cx: &App) -> SharedString {
        read!(self, cx, s => s.value())
    }

    pub fn selection(&self, cx: &App) -> Range<usize> {
        read!(self, cx, s => s.selected_range())
    }

    /// An input method is at work on a word: its keys are not ours.
    pub fn composing(&self, cx: &App) -> bool {
        read!(self, cx, s => s.is_composing())
    }

    pub fn is_focused(&self, window: &Window, cx: &App) -> bool {
        read!(self, cx, s => s.focus_handle(cx).is_focused(window))
    }

    pub fn focus(&self, window: &mut Window, cx: &mut App) {
        let handle = read!(self, cx, s => s.focus_handle(cx));
        window.focus(&handle, cx);
    }

    /// Where the character at `at` is on screen.
    pub fn place(&self, at: usize, cx: &App) -> Bounds<Pixels> {
        read!(self, cx, s => s.range_to_bounds(&(at..at)).unwrap_or_else(|| s.input_bounds()))
    }

    /// The one of `ranges` that lies at this place of the window.
    pub fn over(&self, ranges: impl IntoIterator<Item = Range<usize>>, at: Point<Pixels>, cx: &App) -> Option<usize> {
        read!(self, cx, s => {
            let (ix, _) = s.index_for_mouse_position(at);
            ranges.into_iter().position(|r| (r.contains(&ix) || r.end == ix) && s.range_to_bounds(&r).is_some_and(|b| b.contains(&at)))
        })
    }

    /// One edit: `with` in place of `range`, the cursor behind it.
    pub fn replace(&self, range: Range<usize>, with: String, window: &mut Window, cx: &mut App) {
        change!(self, cx, s => {
            s.set_selected_range(range, cx);
            s.replace(with, window, cx);
        })
    }

    pub fn decorate(&self, marks: Vec<(Range<usize>, HighlightStyle)>, cx: &mut App) {
        let marks = marks.into_iter().map(|(r, style)| TextDecoration::new(r, style));
        let marks: Vec<TextDecoration> = marks.collect();
        change!(self, cx, s => s.set_decorations(marks, cx))
    }

    pub fn redraw(&self, cx: &mut App) {
        change!(self, cx, _s => cx.notify())
    }
}

impl WeakField {
    pub fn upgrade(&self) -> Option<TextField> {
        match self {
            Self::Line(e) => e.upgrade().map(TextField::Line),
            Self::Area(e) => e.upgrade().map(TextField::Area),
        }
    }
}

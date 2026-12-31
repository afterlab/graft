//! What the keyboard reaches comes into view: a scrolled page or dialog follows Tab from part to part.

use gpui_kit::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// Kept by whoever scrolls: the scroll position, and a place in the focus order for each part of the content.
#[derive(Clone)]
pub struct Follow {
    pub scroll: ScrollHandle,
    parts: Rc<RefCell<HashMap<SharedString, FocusHandle>>>,
    /// What had the keyboard when a part was last brought into view: the wheel may move it away again.
    seen: Rc<RefCell<Option<FocusHandle>>>,
}

impl Default for Follow {
    fn default() -> Self {
        Self {
            scroll: ScrollHandle::new(),
            parts: Rc::default(),
            seen: Rc::default(),
        }
    }
}

impl Follow {
    /// The focus handle of the part called `name`, for its `track_focus`. Tab does not stop at it.
    pub fn part(&self, name: impl Into<SharedString>, cx: &mut App) -> FocusHandle {
        self.parts
            .borrow_mut()
            .entry(name.into())
            .or_insert_with(|| cx.focus_handle())
            .clone()
    }

    /// Whether a part itself has the keyboard, and none of its controls.
    pub fn at_rest(&self, window: &Window) -> bool {
        self.parts.borrow().values().any(|p| p.is_focused(window))
    }

    /// Goes into a part (which is relatively positioned): it sees where the part is, and scrolls.
    pub fn watch(&self, part: &FocusHandle) -> impl IntoElement + use<> {
        let (this, part) = (self.clone(), part.clone());
        canvas(
            move |bounds, window, cx| {
                let now = window.focused(cx);
                if !window.last_input_was_keyboard()
                    || *this.seen.borrow() == now
                    || !part.contains_focused(window, cx)
                {
                    return;
                }
                *this.seen.borrow_mut() = now;
                let view = this.scroll.bounds();
                let by = if bounds.top() < view.top() || bounds.size.height > view.size.height {
                    view.top() - bounds.top()
                } else {
                    (view.bottom() - bounds.bottom()).min(px(0.0))
                };
                if by != px(0.0) {
                    let at = this.scroll.offset();
                    this.scroll.set_offset(point(at.x, at.y + by));
                    window.on_next_frame(|window, _| window.refresh());
                }
            },
            |_, _, _, _| {},
        )
        .absolute()
        .inset_0()
    }
}

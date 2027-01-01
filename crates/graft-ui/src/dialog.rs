//! The one dialog of the app. Every question and every form is drawn by [`Dialog`], so they all look and behave alike:
//!
//! - It takes the keyboard when it opens (its first field, or its safe button) and holds it: Tab goes round inside.
//! - Escape is Cancel. Enter is the main button, from any one-line field.
//! - Cancel and the main button stand at the bottom right, and stay in view when the content scrolls. With more than three
//!   answers, or with words that do not fit on one line, they stand one below the other: the main one first, Cancel last.
//! - A question ([`Dialog::question`]) is also cancelled by a click beside it, and a key held from before answers nothing.
//! - With something typed ([`Dialog::dirty`]) Cancel, Escape and closing the window ask "Discard what you typed?" first.
//! - When it closes, the keyboard goes back to what had it before.
//!
//! Three ways to use it, from the simplest:
//!
//! - [`confirm`]: a question with one answer that does something ("Remove this?"); [`confirm_about`] when what it is about
//!   may change or go while it is open.
//! - [`form`]: one or more fields with Save ([`form::Form`]), errors under the field they are about.
//! - [`open`]: a view of your own that draws a [`Dialog`] with the [`Held`] it is given; [`close`] takes it away.
//!
//! All three are drawn by the window over everything else ([`layer`], in the main window and in Preferences), so they can
//! be opened from inside a panel. A view that draws its dialog itself keeps a [`Held`] for as long as it is open.
//!
//! A Save button belongs in a dialog. Outside one, a change is saved at once.
//!
//! Every question before an action the person started is one of these, in the middle of the window it was started in, never
//! a line or a box in a panel. A question stands in its place only where the answer needs what is around it: the
//! Assistant's questions in the chat. `tests::no_question_is_built_past_the_dialog` holds the list.

mod beside;
pub mod form;
#[cfg(test)]
mod tests;

use gpui_kit::base::FocusTrapElement as _;
use gpui_kit::component::input::Enter;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::*;
use graft_tokens as tk;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::Instant;

use crate::actions::{CloseOverlay, ctx};
use crate::follow::Follow;
use crate::theme::{self, StyledExt};
use crate::tip;
use crate::widgets::{ButtonKind, button};

type FilesDropped = Box<dyn Fn(&ExternalPaths, &mut Window, &mut App)>;
type Act = Rc<dyn Fn(&(), &mut Window, &mut App)>;
type Shown = Rc<dyn Fn(&mut Window, &mut App) -> AnyElement>;

/// A question lies over everything: popovers, the messages with Undo, the viewer over the window.
const OVER_ALL: usize = 30;

/// What an open dialog keeps between two draws: its place in the focus order, what had the keyboard before, and whether
/// it asks about what was typed. Make one when the dialog opens and keep it until it closes.
#[derive(Clone)]
pub struct Held(Rc<Kept>);

/// The keys that press a button.
fn answers(key: &Keystroke) -> bool {
    matches!(key.key.as_str(), "enter" | "space")
}

struct Kept {
    /// The dialog itself: the keyboard stays inside it.
    frame: FocusHandle,
    cancel: FocusHandle,
    main: FocusHandle,
    /// Keep Editing, the safe answer of "Discard what you typed?".
    keep: FocusHandle,
    before: RefCell<Option<FocusHandle>>,
    follow: Follow,
    /// What had the keyboard inside the dialog when it asked about what was typed.
    typing: RefCell<Option<FocusHandle>>,
    /// The button that takes the keyboard at the next draw.
    next: RefCell<Option<FocusHandle>>,
    drawn: Cell<bool>,
    dirty: Cell<bool>,
    asking: Cell<bool>,
    /// When Enter or Space came up last.
    released: Cell<Option<Instant>>,
}

impl Held {
    pub fn new(window: &Window, cx: &mut App) -> Self {
        Self::after(window.focused(cx), cx)
    }

    fn after(before: Option<FocusHandle>, cx: &mut App) -> Self {
        let stop = |cx: &mut App| cx.focus_handle().tab_stop(true);
        Self(Rc::new(Kept {
            frame: cx.focus_handle(),
            cancel: stop(cx),
            main: stop(cx),
            keep: stop(cx),
            before: RefCell::new(before),
            follow: Follow::default(),
            typing: RefCell::new(None),
            next: RefCell::new(None),
            drawn: Cell::new(false),
            dirty: Cell::new(false),
            asking: Cell::new(false),
            released: Cell::new(None),
        }))
    }

    /// The dialog closed: the keyboard goes back to what had it before.
    pub fn give_back(&self, window: &mut Window, cx: &mut App) {
        if let Some(before) = self.0.before.borrow().clone() {
            window.focus(&before, cx);
        }
    }

    /// The dialog itself, where Enter presses the main button: for [`Dialog::first`] while that button cannot be pressed
    /// yet.
    pub fn frame(&self) -> FocusHandle {
        self.0.frame.clone()
    }

    /// The next of a few steps in the same dialog: the keyboard starts again on the main button.
    pub fn next_step(&self) {
        *self.0.next.borrow_mut() = Some(self.0.main.clone());
    }

    /// Whether something was typed that closing would lose. If so the dialog asks, and stays.
    pub fn asks_first(&self, window: &mut Window, cx: &mut App) -> bool {
        if !self.0.dirty.get() {
            return false;
        }
        if !self.0.asking.replace(true) {
            *self.0.typing.borrow_mut() = window.focused(cx);
            window.focus(&self.0.keep, cx);
            window.refresh();
        }
        true
    }

    fn keep_editing(&self, window: &mut Window, cx: &mut App) {
        self.0.asking.set(false);
        let typing = self.0.typing.borrow_mut().take();
        window.focus(typing.as_ref().unwrap_or(&self.0.frame), cx);
        window.refresh();
    }

    #[cfg(test)]
    pub(crate) fn is_asking(&self) -> bool {
        self.0.asking.get()
    }

    #[cfg(test)]
    pub(crate) fn has_keyboard(&self, window: &Window, cx: &App) -> bool {
        self.0.frame.contains_focused(window, cx)
    }
}

/// The [`Held`] of a dialog its owner draws while something of its own is open.
#[derive(Default)]
pub struct While(Option<Held>);

impl While {
    /// Another question takes the place of the one on screen: the keyboard starts anew, and still goes back to where it
    /// was before the first.
    pub fn renew(&mut self, cx: &mut App) {
        if let Some(held) = self.0.take() {
            self.0 = Some(Held::after(held.0.before.borrow().clone(), cx));
        }
    }

    /// At every draw: the dialog's `Held` while it is open. When it closes, the keyboard goes back unless something else
    /// took it.
    pub fn open(&mut self, open: bool, window: &mut Window, cx: &mut App) -> Option<Held> {
        if open {
            return Some(self.0.get_or_insert_with(|| Held::new(window, cx)).clone());
        }
        if let Some(held) = self.0.take()
            && held.0.frame.contains_focused(window, cx)
        {
            window.defer(cx, move |window, cx| held.give_back(window, cx));
        }
        None
    }
}

/// How wide a dialog is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Width {
    /// A question.
    #[default]
    Small,
    /// A form.
    Medium,
    /// A list or a table.
    Large,
}

struct Press {
    id: ElementId,
    label: SharedString,
    enabled: bool,
    act: Act,
}

/// One dialog, drawn over its (relatively positioned) parent: the title, the content, the buttons.
#[derive(IntoElement)]
pub struct Dialog {
    id: SharedString,
    title: SharedString,
    held: Held,
    width: Width,
    content: Vec<AnyElement>,
    /// Beside the buttons, at the left: a status, "Details".
    aside: Option<AnyElement>,
    cancel: Option<Press>,
    /// What Escape does in a dialog without a Cancel.
    leave: Option<Act>,
    others: Vec<Press>,
    main: Option<Press>,
    danger: bool,
    cautious: bool,
    busy: bool,
    dirty: bool,
    question: bool,
    first: Option<FocusHandle>,
    beside: Option<Bounds<Pixels>>,
    files: Option<FilesDropped>,
}

impl Dialog {
    pub fn new(id: impl Into<SharedString>, title: impl Into<SharedString>, held: &Held) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            held: held.clone(),
            width: Width::default(),
            content: Vec::new(),
            aside: None,
            cancel: None,
            leave: None,
            others: Vec::new(),
            main: None,
            danger: false,
            cautious: false,
            busy: false,
            dirty: false,
            question: false,
            first: None,
            beside: None,
            files: None,
        }
    }

    fn press(
        &self,
        part: &str,
        label: impl Into<SharedString>,
        enabled: bool,
        act: impl Fn(&(), &mut Window, &mut App) + 'static,
    ) -> Press {
        let id = SharedString::from(format!("{}-{part}", self.id));
        Press {
            id: id.into(),
            label: label.into(),
            enabled,
            act: Rc::new(act),
        }
    }

    pub fn width(mut self, width: Width) -> Self {
        self.width = width;
        self
    }

    /// A paragraph in the quiet ink: what happens, or what the dialog is for.
    pub fn text(self, text: impl Into<SharedString>) -> Self {
        let text = text.into();
        let ix = self.content.len();
        self.child(
            div()
                .id(("dialog-text", ix))
                .role(Role::Paragraph)
                .aria_label(text.clone())
                .text_color(theme::color(tk::ColorRole::Muted))
                .child(text),
        )
    }

    /// Something at the left of the buttons.
    pub fn aside(mut self, aside: impl IntoElement) -> Self {
        self.aside = Some(aside.into_any_element());
        self
    }

    /// The button that changes nothing; Escape presses it too. Its id is "<dialog>-cancel".
    pub fn cancel(
        mut self,
        label: impl Into<SharedString>,
        act: impl Fn(&(), &mut Window, &mut App) + 'static,
    ) -> Self {
        self.cancel = Some(self.press("cancel", label, true, act));
        self
    }

    /// What Escape does when no button changes nothing (the last page of a tour has only Back and Done).
    pub fn on_escape(mut self, act: impl Fn(&(), &mut Window, &mut App) + 'static) -> Self {
        self.leave = Some(Rc::new(act));
        self
    }

    /// A button between Cancel and the main one ("Discard"). Its id is "<dialog>-<part>".
    pub fn other(
        mut self,
        part: &str,
        label: impl Into<SharedString>,
        act: impl Fn(&(), &mut Window, &mut App) + 'static,
    ) -> Self {
        self.others.push(self.press(part, label, true, act));
        self
    }

    /// The button the dialog is for; Enter in a one-line field presses it too. Its id is "<dialog>-main".
    pub fn main(
        mut self,
        label: impl Into<SharedString>,
        enabled: bool,
        act: impl Fn(&(), &mut Window, &mut App) + 'static,
    ) -> Self {
        self.main = Some(self.press("main", label, enabled, act));
        self
    }

    /// The main button takes something away for good: it is red, and the keyboard starts on Cancel.
    pub fn danger(mut self) -> Self {
        self.danger = true;
        self
    }

    /// The keyboard starts on Cancel: for a yes that should not come from an Enter typed for something else.
    pub fn cautious(mut self, cautious: bool) -> Self {
        self.cautious = cautious;
        self
    }

    /// The main button's work goes on: no button can be pressed, and Escape does nothing.
    pub fn busy(mut self, busy: bool) -> Self {
        self.busy = busy;
        self
    }

    /// Something was typed that Cancel would lose.
    pub fn dirty(mut self, dirty: bool) -> Self {
        self.dirty = dirty;
        self
    }

    /// It asks before something happens: a click beside it is Cancel, and a key that was held down when it opened presses
    /// none of its buttons.
    pub fn question(mut self) -> Self {
        self.question = true;
        self
    }

    /// Points at something in the window: a ring round it, the rest dimmed, and the dialog where it does not cover it.
    /// Without a place the dialog stands in the middle as usual.
    pub fn beside(mut self, target: Option<Bounds<Pixels>>) -> Self {
        self.beside = target;
        self
    }

    /// Takes files dropped anywhere on the window while it is open. The dialog lies over what is around it, so an element
    /// that holds it hears of no drop.
    pub fn on_files(
        mut self,
        take: impl Fn(&ExternalPaths, &mut Window, &mut App) + 'static,
    ) -> Self {
        self.files = Some(Box::new(take));
        self
    }

    /// Where the keyboard starts (a field), instead of on a button.
    pub fn first(mut self, first: FocusHandle) -> Self {
        self.first = Some(first);
        self
    }
}

impl ParentElement for Dialog {
    fn extend(&mut self, elements: impl IntoIterator<Item = AnyElement>) {
        self.content.extend(elements);
    }
}

impl RenderOnce for Dialog {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let kept = self.held.0.clone();
        kept.dirty.set(self.dirty && !self.busy);
        if !self.dirty {
            kept.asking.set(false);
        }
        let asking = kept.asking.get();
        if !kept.drawn.replace(true) {
            let can = self.main.as_ref().is_some_and(|m| m.enabled) && !self.busy;
            let first = self.first.clone().unwrap_or_else(|| match () {
                _ if can && !self.danger && !self.cautious => kept.main.clone(),
                _ if self.cancel.is_some() && !self.busy => kept.cancel.clone(),
                _ => kept.frame.clone(),
            });
            // After this draw: a handle takes the keyboard only once it is part of the window.
            window.defer(cx, move |window, cx| window.focus(&first, cx));
        } else if let Some(next) = kept.next.borrow_mut().take() {
            window.defer(cx, move |window, cx| window.focus(&next, cx));
        } else {
            // The button that had the keyboard is gone, or cannot be pressed now: the dialog itself keeps it.
            let press =
                |b: &Option<Press>| b.as_ref().is_some_and(|b| b.enabled) && !self.busy && !asking;
            let lost = |handle: &FocusHandle, there: bool| !there && handle.is_focused(window);
            if lost(&kept.cancel, press(&self.cancel))
                || lost(&kept.main, press(&self.main))
                || lost(&kept.keep, asking)
            {
                let to = if asking {
                    kept.keep.clone()
                } else {
                    kept.frame.clone()
                };
                window.defer(cx, move |window, cx| window.focus(&to, cx));
            }
        }

        let held = self.held.clone();
        let cancel = self
            .cancel
            .as_ref()
            .map(|c| c.act.clone())
            .or(self.leave.clone())
            .filter(|_| !self.busy);
        let leave: Act = Rc::new(move |_, window, cx| {
            if let Some(cancel) = &cancel
                && !held.asks_first(window, cx)
            {
                cancel(&(), window, cx);
            }
        });
        let beside = leave.clone();
        let held = self.held.clone();
        let escape: Act = {
            let leave = leave.clone();
            Rc::new(move |_, window, cx| match held.0.asking.get() {
                true => held.keep_editing(window, cx),
                false => leave(&(), window, cx),
            })
        };
        let accept: Option<Act> = self
            .main
            .as_ref()
            .filter(|m| m.enabled && !self.busy && !asking)
            .map(|m| m.act.clone());

        let place = |b: Press, kind: ButtonKind, focus: Option<&FocusHandle>, busy: bool| {
            let act = b.act;
            let enabled = b.enabled && !busy;
            button(b.id, b.label, kind, enabled)
                .when_some(focus.filter(|_| enabled), |d, f| d.track_focus(f))
                .when(enabled, |d| {
                    d.on_click(move |_, window, cx| act(&(), window, cx))
                })
        };
        let mut buttons: Vec<Stateful<Div>> = Vec::new();
        let width = theme::scaled(match self.width {
            Width::Small => tk::dialog::SMALL,
            Width::Medium => tk::dialog::MEDIUM,
            Width::Large => tk::dialog::LARGE,
        });
        // Beside something on screen there may be less room than the dialog likes.
        let spot = self.beside.map(|target| {
            let gap = theme::px_space(tk::Space::M);
            let target = target.dilate(theme::px_space(tk::Space::Xs));
            // Whole pixels, or a line of light shows between two parts of the shade.
            let (from, to) = (target.origin, target.bottom_right());
            let target = Bounds::from_corners(
                point(from.x.floor(), from.y.floor()),
                point(to.x.ceil(), to.y.ceil()),
            );
            let least = theme::scaled(tk::dialog::BESIDE_MIN);
            let place = beside::place(target, window.viewport_size(), width, gap, least);
            (target, place)
        });
        let outer = match &spot {
            Some((_, place)) => place.area.size.width,
            None => window.viewport_size().width - theme::px_space(tk::Space::L) * 2.0,
        };
        // Inside its padding and its border.
        let room = width.min(outer) - theme::px_space(tk::Space::L) * 2.0 - px(2.0);
        let labels: Vec<SharedString> = if asking {
            vec!["Discard".into(), "Keep Editing".into()]
        } else {
            let all = self.cancel.iter().chain(&self.others).chain(&self.main);
            all.map(|b| b.label.clone()).collect()
        };
        let stacked = !one_line(&labels, room, window);
        if asking {
            let (held, discard) = (
                self.held.clone(),
                self.cancel.as_ref().map(|c| c.act.clone()),
            );
            let keep = self.press("keep", "Keep Editing", true, move |_, window, cx| {
                held.keep_editing(window, cx)
            });
            let discard = self.press("discard-typed", "Discard", true, move |_, window, cx| {
                if let Some(discard) = &discard {
                    discard(&(), window, cx);
                }
            });
            buttons.push(place(discard, ButtonKind::Danger, None, false));
            buttons.push(place(keep, ButtonKind::Primary, Some(&kept.keep), false));
        } else {
            if let Some(c) = self.cancel {
                buttons.push(place(
                    Press { act: leave, ..c },
                    ButtonKind::Secondary,
                    Some(&kept.cancel),
                    self.busy,
                ));
            }
            buttons.extend(
                self.others
                    .into_iter()
                    .map(|b| place(b, ButtonKind::Secondary, None, self.busy)),
            );
            if let Some(m) = self.main {
                let kind = if self.danger {
                    ButtonKind::Danger
                } else {
                    ButtonKind::Primary
                };
                buttons.push(place(m, kind, Some(&kept.main), self.busy));
            }
        }
        let aside = match asking {
            true => Some(
                div()
                    .text_color(theme::color(tk::ColorRole::Foreground))
                    .child("Discard what you typed?")
                    .into_any_element(),
            ),
            false => self.aside,
        };
        let footer = div().flex_none().flex().gap(theme::px_space(tk::Space::S));
        let footer = match stacked {
            // One below the other, each as wide as the dialog: the main one first, Cancel last.
            true => footer
                .flex_col()
                .children(aside)
                .children(buttons.into_iter().rev()),
            false => footer
                .flex_wrap()
                .items_center()
                .justify_end()
                .child(div().flex_1().min_w_0().children(aside))
                .children(buttons),
        };

        let parts: Vec<_> = self
            .content
            .into_iter()
            .enumerate()
            .map(|(i, content)| {
                let part = kept.follow.part(i.to_string(), cx);
                div()
                    .relative()
                    .flex_none()
                    .w_full()
                    .track_focus(&part)
                    .child(content)
                    .child(kept.follow.watch(&part))
            })
            .collect();
        let (frame, follow) = (kept.frame.clone(), kept.follow.clone());
        let scroll = follow.scroll.clone();
        let (by_action, by_key) = (escape.clone(), escape);
        let (by_field, by_frame) = (accept.clone(), accept);
        let id = self.id.clone();
        let panel = div()
            .id(self.id.clone())
            .debug_selector(move || id.to_string())
            .role(if self.danger {
                Role::AlertDialog
            } else {
                Role::Dialog
            })
            .aria_label(self.title.clone())
            .key_context(ctx::DIALOG)
            .when(self.question, |d| {
                let (up, down) = (kept.clone(), kept.clone());
                d.occlude()
                    .capture_key_up(move |e, _, cx| {
                        if answers(&e.keystroke) {
                            up.released.set(Some(cx.background_executor().now()));
                        }
                    })
                    .capture_key_down(move |e, window, cx| {
                        // X11 tells a held key as one that comes up and goes down again in the same moment.
                        let now = cx.background_executor().now();
                        let again = down.released.get().is_some_and(|up| {
                            now.saturating_duration_since(up) < tk::timing::KEY_REPEAT
                        });
                        if answers(&e.keystroke) && (e.is_held || again) {
                            window.prevent_default();
                            cx.stop_propagation();
                        }
                    })
            })
            .on_action(move |_: &CloseOverlay, window, cx| by_action(&(), window, cx))
            .on_action(move |_: &Enter, window, cx| {
                if let Some(accept) = &by_field {
                    accept(&(), window, cx);
                }
            })
            .on_key_down(
                move |e: &KeyDownEvent, window, cx| match e.keystroke.key.as_str() {
                    "escape" => {
                        by_key(&(), window, cx);
                        cx.stop_propagation();
                    }
                    // A button that has the keyboard is pressed by its own Enter.
                    "enter" if frame.is_focused(window) || follow.at_rest(window) => {
                        if let Some(accept) = &by_frame {
                            accept(&(), window, cx);
                        }
                        cx.stop_propagation();
                    }
                    // A long text has nothing in it for Tab to go to.
                    key @ ("pageup" | "pagedown" | "home" | "end") => {
                        let (page, most) = (scroll.bounds().size.height, scroll.max_offset().y);
                        let at = scroll.offset();
                        let y = match key {
                            "pageup" => at.y + page,
                            "pagedown" => at.y - page,
                            "home" => px(0.0),
                            _ => -most,
                        };
                        scroll.set_offset(point(at.x, y.clamp(-most, px(0.0))));
                        window.refresh();
                        cx.stop_propagation();
                    }
                    _ => {}
                },
            )
            .w(width)
            .max_w_full()
            .max_h_full()
            .flex()
            .flex_col()
            .gap(theme::px_space(tk::Space::M))
            .p(theme::px_space(tk::Space::L))
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_1()
            .border_color(theme::color(tk::ColorRole::BorderHover))
            .bg(theme::color(tk::ColorRole::SurfaceRaised))
            .elevation(tk::Elevation::Dialog)
            .text_color(theme::color(tk::ColorRole::Foreground))
            .type_role(tk::TypeRole::Ui)
            .child(tip::modal(SharedString::from(format!("{}-mark", self.id))))
            .child(
                div()
                    .flex_none()
                    .type_role(tk::TypeRole::Title)
                    .child(self.title),
            )
            .when(!parts.is_empty(), |d| {
                let id = SharedString::from(format!("{}-content", self.id));
                // A long content scrolls; the title and the buttons stay in view.
                d.child(
                    div()
                        .relative()
                        .min_h_0()
                        .flex()
                        .flex_col()
                        .vertical_scrollbar(&kept.follow.scroll)
                        .child(
                            div()
                                .id(id)
                                .min_h_0()
                                .flex()
                                .flex_col()
                                .gap(theme::px_space(tk::Space::M))
                                .overflow_y_scroll()
                                .track_scroll(&kept.follow.scroll)
                                .children(parts),
                        ),
                )
            })
            .child(footer)
            .focus_trap(SharedString::from(format!("{}-trap", self.id)), &kept.frame);
        let shade =
            theme::hsla(tk::color(tk::ColorRole::CanvasBlack).with_alpha(tk::SCRIM_OPACITY));
        let scrim = div()
            .id(SharedString::from(format!("{}-scrim", self.id)))
            .absolute()
            .inset_0()
            .occlude()
            .when(self.question, |d| {
                // The second click of a double click on the button that asked is no answer.
                d.on_click(move |e, window, cx| {
                    if e.click_count() < 2 {
                        beside(&(), window, cx);
                    }
                })
            })
            .when_some(self.files, |d, take| d.on_drop(take));
        let Some((target, place)) = spot else {
            return scrim
                .p(theme::px_space(tk::Space::L))
                .flex()
                .items_center()
                .justify_center()
                .bg(shade)
                .child(panel);
        };
        let room = window.viewport_size();
        let at = |b: Bounds<Pixels>| {
            div()
                .absolute()
                .left(b.left())
                .top(b.top())
                .w(b.size.width)
                .h(b.size.height)
        };
        let ring = at(target)
            .rounded(theme::px_radius(tk::Radius::Large))
            .border_2()
            .border_color(theme::color(tk::ColorRole::Accent));
        let shades = beside::around(target, room).map(|b| at(b).bg(shade));
        scrim.children(shades).child(ring).child(
            at(place.area)
                .flex()
                .flex_col()
                .map(|d| match place.stands {
                    beside::Stands::Top => d.justify_start(),
                    beside::Stands::Bottom => d.justify_end(),
                    beside::Stands::Middle => d.justify_center(),
                })
                .child(panel),
        )
    }
}

/// Whether the answers stand side by side: three at most, and all on one line with room for them.
fn one_line(labels: &[SharedString], room: Pixels, window: &Window) -> bool {
    let role = tk::font(tk::TypeRole::Ui);
    let mut face = font(role.family);
    face.weight = FontWeight(f32::from(role.weight));
    let size = theme::scaled(role.size);
    // A button is its word, the room beside it and its frame.
    let around = theme::px_space(tk::Space::M) * 2.0 + px(2.0);
    let gap = theme::px_space(tk::Space::S);
    let mut wide = gap * labels.len().saturating_sub(1) as f32;
    for label in labels {
        let run = TextRun {
            len: label.len(),
            font: face.clone(),
            color: Hsla::default(),
            background_color: None,
            underline: None,
            strikethrough: None,
        };
        let line = window
            .text_system()
            .shape_line(label.clone(), size, &[run], None);
        wide += line.width + around;
    }
    labels.len() <= 3 && wide <= room
}

struct Layer {
    view: AnyView,
    held: Held,
}

/// The dialogs opened with [`open`], by window; the last one is on top.
#[derive(Default)]
struct Layers(HashMap<WindowId, Vec<Layer>>);

impl Global for Layers {}

/// Opens a dialog over the window: `build` makes the view that draws a [`Dialog`] with the [`Held`] it gets.
pub fn open<V: Render>(
    window: &mut Window,
    cx: &mut App,
    build: impl FnOnce(Held, &mut Window, &mut Context<V>) -> V,
) -> Entity<V> {
    let held = Held::new(window, cx);
    let view = cx.new(|cx| build(held.clone(), window, cx));
    let there: Vec<WindowId> = cx.windows().iter().map(|w| w.window_id()).collect();
    let id = window.window_handle().window_id();
    let layers = &mut cx.default_global::<Layers>().0;
    layers.retain(|w, _| *w == id || there.contains(w));
    layers.entry(id).or_default().push(Layer {
        view: view.clone().into(),
        held,
    });
    window.refresh();
    view
}

/// Closes the dialog on top, and gives the keyboard back.
pub fn close(window: &mut Window, cx: &mut App) {
    let id = window.window_handle().window_id();
    if let Some(top) = cx
        .default_global::<Layers>()
        .0
        .get_mut(&id)
        .and_then(Vec::pop)
    {
        top.held.give_back(window, cx);
        window.refresh();
    }
}

/// Whether a dialog opened with [`open`] is on screen in this window.
pub fn is_open(window: &Window, cx: &App) -> bool {
    let id = window.window_handle().window_id();
    cx.try_global::<Layers>()
        .and_then(|l| l.0.get(&id))
        .is_some_and(|l| !l.is_empty())
}

/// The window is about to close: true when a dialog holds something typed. It asks, and the window stays.
pub fn holds_window(window: &mut Window, cx: &mut App) -> bool {
    let id = window.window_handle().window_id();
    let top = cx
        .try_global::<Layers>()
        .and_then(|l| l.0.get(&id))
        .and_then(|l| l.last())
        .map(|l| l.held.clone());
    top.is_some_and(|held| held.asks_first(window, cx))
}

/// The form on top, for tests that fill it in.
#[cfg(test)]
pub(crate) fn top_form(window: &Window, cx: &App) -> Option<Entity<form::FormView>> {
    top_view(window, cx)
}

/// The dialog in front, when it is a `V`.
#[cfg(test)]
pub(crate) fn top_view<V: 'static>(window: &Window, cx: &App) -> Option<Entity<V>> {
    let id = window.window_handle().window_id();
    let layers = cx.try_global::<Layers>()?.0.get(&id)?;
    layers.last()?.view.clone().downcast().ok()
}

/// The open dialogs, for a window's root to draw above everything else.
pub fn layer(window: &Window, cx: &App) -> Vec<AnyElement> {
    let id = window.window_handle().window_id();
    let layers = cx.try_global::<Layers>().and_then(|l| l.0.get(&id));
    layers
        .into_iter()
        .flatten()
        .map(|l| {
            div()
                .absolute()
                .inset_0()
                .child(l.view.clone())
                .into_any_element()
        })
        .collect()
}

/// A question before something happens: what it is about, what becomes of it, and the answers.
pub struct Ask {
    title: SharedString,
    shown: Option<Shown>,
    text: Vec<SharedString>,
    yes: SharedString,
    does: Act,
    others: Vec<(&'static str, SharedString, Act)>,
    no: SharedString,
    danger: bool,
    cautious: bool,
}

impl Ask {
    /// `title` names the thing ("Delete harbour.png?"), `yes` what happens ("Delete"), never "OK".
    pub fn new(title: impl Into<SharedString>, yes: impl Into<SharedString>) -> Self {
        Self {
            title: title.into(),
            shown: None,
            text: Vec::new(),
            yes: yes.into(),
            does: Rc::new(|_, _, _| {}),
            others: Vec::new(),
            no: "Cancel".into(),
            danger: false,
            cautious: false,
        }
    }

    /// For what cannot be taken back: the button is red and the keyboard starts on Cancel.
    pub fn danger(title: impl Into<SharedString>, yes: impl Into<SharedString>) -> Self {
        Self {
            danger: true,
            ..Self::new(title, yes)
        }
    }

    /// The keyboard starts on Cancel: nothing is lost, but it takes long or costs much to have it again.
    pub fn cautious(mut self) -> Self {
        self.cautious = true;
        self
    }

    /// The word on the button that does nothing, when "Cancel" does not fit: something is only being said.
    pub fn no(mut self, no: impl Into<SharedString>) -> Self {
        self.no = no.into();
        self
    }

    /// A paragraph: what goes, and what stays.
    pub fn text(mut self, text: impl Into<SharedString>) -> Self {
        self.text.push(text.into());
        self
    }

    /// What it is about, as a picture under the title.
    pub fn show(mut self, shown: impl Fn(&mut Window, &mut App) -> AnyElement + 'static) -> Self {
        self.shown = Some(Rc::new(shown));
        self
    }

    /// What `yes` does, once the question is closed.
    pub fn does(mut self, act: impl Fn(&mut Window, &mut App) + 'static) -> Self {
        self.does = Rc::new(move |_, window, cx| act(window, cx));
        self
    }

    /// Its title, its text and the word on its button.
    #[cfg(test)]
    pub(crate) fn words(&self) -> (String, String, String) {
        (
            self.title.to_string(),
            self.text.join(" "),
            self.yes.to_string(),
        )
    }

    /// Another answer that does something, beside the main one. Its button's id is "ask-<part>".
    pub fn or(
        mut self,
        part: &'static str,
        label: impl Into<SharedString>,
        act: impl Fn(&mut Window, &mut App) + 'static,
    ) -> Self {
        let act: Act = Rc::new(move |_, window, cx| act(window, cx));
        self.others.push((part, label.into(), act));
        self
    }
}

/// Reads what the question is about once more: what it says now, or nothing when that is gone.
type Again = Box<dyn Fn(&App) -> Option<Ask>>;

struct Question {
    ask: Ask,
    again: Option<Again>,
    held: Held,
    answered: Rc<Cell<bool>>,
    _about: Option<Subscription>,
}

impl Question {
    fn new(ask: Ask, held: Held) -> Self {
        Self {
            ask,
            again: None,
            held,
            answered: Rc::default(),
            _about: None,
        }
    }

    fn look_again(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match self.again.as_ref().and_then(|again| again(cx)) {
            Some(ask) => {
                self.ask = ask;
                cx.notify();
            }
            None if self.answered.replace(true) => {}
            None => {
                let me = cx.entity_id();
                window.defer(cx, move |window, cx| take_away(me, window, cx));
            }
        }
    }
}

impl Render for Question {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // Closed first, so the answer may open the next dialog; and once, however often it is pressed.
        let answer = |act: &Act| {
            let (act, answered) = (act.clone(), self.answered.clone());
            move |_: &(), window: &mut Window, cx: &mut App| {
                if !answered.replace(true) {
                    close(window, cx);
                    act(&(), window, cx);
                }
            }
        };
        let nothing: Act = Rc::new(|_, _, _| {});
        let shown = self.ask.shown.clone().map(|shown| shown(window, cx));
        let mut dialog = Dialog::new("ask", self.ask.title.clone(), &self.held)
            .question()
            .cautious(self.ask.cautious)
            .children(shown)
            .cancel(self.ask.no.clone(), answer(&nothing));
        for text in &self.ask.text {
            dialog = dialog.text(text.clone());
        }
        for (part, label, act) in &self.ask.others {
            dialog = dialog.other(part, label.clone(), answer(act));
        }
        dialog = dialog.main(self.ask.yes.clone(), true, answer(&self.ask.does));
        if self.ask.danger {
            dialog = dialog.danger();
        }
        deferred(div().absolute().inset_0().child(dialog)).with_priority(OVER_ALL)
    }
}

/// Takes one dialog of the window away, also when another one lies over it.
fn take_away(view: EntityId, window: &mut Window, cx: &mut App) {
    let id = window.window_handle().window_id();
    let layers = cx.default_global::<Layers>().0.get_mut(&id);
    let Some(layers) = layers else { return };
    let Some(at) = layers.iter().position(|l| l.view.entity_id() == view) else {
        return;
    };
    let gone = layers.remove(at);
    match layers.get(at) {
        // The one over it gives the keyboard back to where it was before both.
        Some(over) => over.held.0.before.replace(gone.held.0.before.take()),
        None => {
            gone.held.give_back(window, cx);
            None
        }
    };
    window.refresh();
}

/// Cancels the question in front, when something more urgent asks (Quit): two questions never lie over each other then.
pub fn withdraw(window: &mut Window, cx: &mut App) {
    let id = window.window_handle().window_id();
    let layers = cx.try_global::<Layers>().and_then(|l| l.0.get(&id));
    let top = layers.and_then(|l| l.last()).map(|l| l.view.clone());
    if top.is_some_and(|view| view.downcast::<Question>().is_ok()) {
        close(window, cx);
    }
}

/// Asks `ask` over the window; `yes` runs after the answer. Cancel, Escape and a click beside it do nothing.
pub fn confirm(
    ask: Ask,
    window: &mut Window,
    cx: &mut App,
    yes: impl FnOnce(&mut Window, &mut App) + 'static,
) {
    let yes = RefCell::new(Some(yes));
    let ask = ask.does(move |window, cx| {
        if let Some(yes) = yes.borrow_mut().take() {
            yes(window, cx);
        }
    });
    open(window, cx, |held, _, _| Question::new(ask, held));
}

/// Asks about something that may change while the question is open: `say` is read again whenever `about` changes. With
/// nothing to say the question closes (or does not open). What the answers do stands in the [`Ask`].
pub fn confirm_about<T: 'static>(
    about: &Entity<T>,
    window: &mut Window,
    cx: &mut App,
    say: impl Fn(&T, &App) -> Option<Ask> + 'static,
) {
    let about = about.clone();
    // Whoever asks is often in the middle of changing `about`: it is read after that.
    window.defer(cx, move |window, cx| {
        let Some(ask) = say(about.read(cx), cx) else {
            return;
        };
        open(window, cx, |held, window, cx| {
            let watch = cx.observe_in(&about, window, |this: &mut Question, _, window, cx| {
                this.look_again(window, cx)
            });
            let about = about.downgrade();
            Question {
                again: Some(Box::new(move |cx| say(about.upgrade()?.read(cx), cx))),
                _about: Some(watch),
                ..Question::new(ask, held)
            }
        });
    });
}

/// The question in front, for tests: its title and what it says.
#[cfg(test)]
pub(crate) fn asked(window: &Window, cx: &App) -> Option<(String, Vec<String>)> {
    let question = top_view::<Question>(window, cx)?;
    let ask = &question.read(cx).ask;
    let text = ask.text.iter().map(|t| t.to_string()).collect();
    Some((ask.title.to_string(), text))
}

/// A view with the dialogs of its window over it, as the windows of the app draw them, for tests of one panel.
#[cfg(test)]
pub(crate) struct Under(pub AnyView);

#[cfg(test)]
impl Render for Under {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .relative()
            .size_full()
            .child(self.0.clone())
            .children(layer(window, cx))
    }
}

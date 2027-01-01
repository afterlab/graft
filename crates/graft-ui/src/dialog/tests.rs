//! What every dialog keeps to: the keyboard stays inside, Escape cancels, Enter in a field saves, what was typed is not
//! lost without a question, the keyboard goes back, and the buttons stay in view in a small window.

use super::form::{Field, Form, FormView, Problem};
use super::{Ask, Held, Layers, confirm, holds_window, is_open, layer};
use crate::actions::ctx;
use crate::widgets::{ButtonKind, button};
use gpui_kit::component::Root;
use gpui_kit::{
    App, AppContext as _, ClickEvent, Context, Entity, FocusHandle, InteractiveElement as _,
    IntoElement, KeyUpEvent, Keystroke, Modifiers, ParentElement as _, Render,
    StatefulInteractiveElement as _, Styled as _, Task, TestAppContext, VisualTestContext, Window,
    div, px, size,
};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A window with two buttons behind the dialogs.
struct Page {
    behind: FocusHandle,
    pressed: Rc<Cell<usize>>,
}

impl Render for Page {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let press = || {
            let pressed = self.pressed.clone();
            move |_: &ClickEvent, _: &mut Window, _: &mut App| pressed.set(pressed.get() + 1)
        };
        div()
            .key_context(ctx::SHELL)
            .relative()
            .size_full()
            .child(
                button("behind", "Behind", ButtonKind::Secondary, true)
                    .track_focus(&self.behind)
                    .on_click(press()),
            )
            .child(
                button("behind-too", "Behind too", ButtonKind::Secondary, true).on_click(press()),
            )
            .children(layer(window, cx))
    }
}

struct Test<'a> {
    page: Entity<Page>,
    cx: &'a mut VisualTestContext,
}

fn page(cx: &mut TestAppContext) -> Test<'_> {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
    });
    let mut page = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let view = cx.new(|cx| Page {
            behind: cx.focus_handle().tab_stop(true),
            pressed: Rc::default(),
        });
        page = Some(view.clone());
        Root::new(view, window, cx)
    });
    let page = page.unwrap();
    let behind = page.read_with(cx, |p, _| p.behind.clone());
    cx.update(|window, cx| window.focus(&behind, cx));
    cx.run_until_parked();
    Test { page, cx }
}

impl Test<'_> {
    fn draw(&mut self) {
        self.cx.run_until_parked();
        self.cx.update(|window, cx| window.draw(cx).clear(cx));
        self.cx.run_until_parked();
    }

    /// Down and up: a button is pressed when the key comes up.
    fn key(&mut self, key: &'static str) {
        self.cx.simulate_keystrokes(key);
        self.cx.simulate_event(KeyUpEvent {
            keystroke: Keystroke::parse(key).unwrap(),
        });
        self.draw();
    }

    fn click(&mut self, selector: &'static str) {
        let at = self
            .cx
            .debug_bounds(selector)
            .unwrap_or_else(|| panic!("{selector} is not on screen"))
            .center();
        self.cx.simulate_click(at, Modifiers::default());
        self.draw();
    }

    fn held(&mut self) -> Held {
        self.cx.update(|window, cx| {
            let id = window.window_handle().window_id();
            cx.global::<Layers>().0[&id]
                .last()
                .expect("an open dialog")
                .held
                .clone()
        })
    }

    fn open(&mut self) -> bool {
        self.cx.update(|window, cx| is_open(window, cx))
    }

    fn inside(&mut self) -> bool {
        let held = self.held();
        self.cx.update(|window, cx| held.has_keyboard(window, cx))
    }

    fn ask(&mut self, ask: Ask) -> Rc<Cell<usize>> {
        let yes = Rc::new(Cell::new(0));
        let said = yes.clone();
        self.cx
            .update(|window, cx| confirm(ask, window, cx, move |_, _| said.set(said.get() + 1)));
        self.draw();
        yes
    }

    fn back(&mut self) -> bool {
        let behind = self.page.read_with(self.cx, |p, _| p.behind.clone());
        self.cx.update(|window, _| behind.is_focused(window))
    }

    fn pressed(&mut self) -> usize {
        self.page.read_with(self.cx, |p, _| p.pressed.get())
    }
}

#[gpui_kit::test]
fn the_keyboard_stays_inside_and_goes_back(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let yes = t.ask(Ask::new("Install it?", "Install").text("It is 2 MB."));
    assert!(t.inside(), "the dialog has the keyboard at once");
    for key in [
        "tab",
        "tab",
        "tab",
        "shift-tab",
        "shift-tab",
        "shift-tab",
        "shift-tab",
    ] {
        t.key(key);
        assert!(t.inside(), "{key} left the dialog");
    }
    t.key("escape");
    assert!(!t.open() && t.back());
    assert_eq!((yes.get(), t.pressed()), (0, 0));
}

#[gpui_kit::test]
fn enter_answers_a_question_once_and_a_dangerous_one_starts_on_cancel(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let yes = t.ask(Ask::new("Install it?", "Install"));
    t.key("enter");
    assert_eq!((yes.get(), t.open()), (1, false));

    let yes = t.ask(Ask::danger("Remove API_KEY?", "Remove"));
    t.key("enter");
    assert_eq!((yes.get(), t.open()), (0, false), "Enter is Cancel here");
    let yes = t.ask(Ask::danger("Remove API_KEY?", "Remove"));
    t.key("tab");
    t.key("enter");
    assert_eq!((yes.get(), t.open()), (1, false));
    assert_eq!(t.pressed(), 0);
}

#[gpui_kit::test]
fn a_dialog_on_a_dialog_gives_the_keyboard_back_to_it(cx: &mut TestAppContext) {
    let mut t = page(cx);
    t.ask(Ask::new("First?", "Yes"));
    let first = t.held();
    t.ask(Ask::danger("Second?", "Yes"));
    t.key("tab");
    t.key("tab");
    t.key("tab");
    assert!(t.inside());
    t.key("escape");
    assert!(t.open() && t.cx.update(|window, cx| first.has_keyboard(window, cx)));
    t.key("escape");
    assert!(!t.open() && t.back());
}

/// A form with a name and a switched-on field; "taken" is refused.
fn form(t: &mut Test<'_>) -> (Entity<FormView>, std::sync::Arc<AtomicUsize>) {
    let saved = std::sync::Arc::new(AtomicUsize::new(0));
    let count = saved.clone();
    let view = t.cx.update(|window, cx| {
        Form::new("Add a name")
            .field(Field::new("name", "Name").hint("A name"))
            .field(Field::switch("more", "More", false))
            .field(Field::new("note", "Note").when(|v| v.on("more")))
            .open(window, cx, move |values, _, _| {
                if values.text("name") == "taken" {
                    return Task::ready(Err(Problem::at("name", "This name is taken.")));
                }
                count.fetch_add(1, Ordering::SeqCst);
                Task::ready(Ok(()))
            })
    });
    t.draw();
    (view, saved)
}

#[gpui_kit::test]
fn enter_in_a_field_saves_and_a_refused_text_stays(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let (view, saved) = form(&mut t);
    assert!(t.inside());
    t.cx.simulate_input("taken");
    t.key("enter");
    assert!(t.open(), "it stays open");
    assert_eq!(
        view.read_with(t.cx, |f, _| f.problem().cloned()),
        Some(Problem::at("name", "This name is taken."))
    );
    assert_eq!(
        view.read_with(t.cx, |f, cx| f.values(cx).text("name").to_owned()),
        "taken"
    );
    assert!(t.inside(), "the cursor is back in the field");
    t.cx.simulate_input("2");
    t.draw();
    assert_eq!(
        view.read_with(t.cx, |f, _| f.problem().cloned()),
        None,
        "it was about the text before"
    );
    t.key("enter");
    assert_eq!((t.open(), saved.load(Ordering::SeqCst)), (false, 1));
    assert!(t.back());
}

#[gpui_kit::test]
fn what_was_typed_is_not_lost_without_a_question(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let (view, saved) = form(&mut t);
    // Nothing typed: it closes at once.
    t.key("escape");
    assert!(!t.open());

    let (view_2, saved_2) = form(&mut t);
    t.cx.simulate_input("abc");
    t.key("escape");
    assert!(t.open() && t.held().is_asking());
    t.key("escape");
    assert!(
        t.open() && !t.held().is_asking(),
        "Escape again goes on with the typing"
    );
    t.cx.simulate_input("d");
    t.draw();
    assert_eq!(
        view_2.read_with(t.cx, |f, cx| f.values(cx).text("name").to_owned()),
        "abcd"
    );

    t.click("form-cancel");
    assert!(t.held().is_asking());
    t.click("form-keep");
    assert!(t.cx.update(holds_window), "closing the window asks too");
    t.draw();
    t.click("form-discard-typed");
    assert!(!t.open() && t.back());
    assert!(!t.cx.update(holds_window));
    assert_eq!(
        (saved.load(Ordering::SeqCst), saved_2.load(Ordering::SeqCst)),
        (0, 0)
    );
    drop(view);
}

#[gpui_kit::test]
fn a_switch_shows_the_fields_it_is_about(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let (view, _) = form(&mut t);
    let before = t.cx.debug_bounds("form").unwrap().size.height;
    view.update(t.cx, |f, cx| f.turn("more", cx));
    t.draw();
    assert!(t.cx.debug_bounds("form").unwrap().size.height > before);
}

#[gpui_kit::test]
fn a_shortcut_of_the_window_rests_behind_a_dialog(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let ran = Rc::new(Cell::new(0));
    let count = ran.clone();
    t.cx.update(|_, cx| {
        cx.on_action(move |_: &crate::actions::RunGraph, _| count.set(count.get() + 1));
    });
    t.key("ctrl-enter");
    assert_eq!(ran.get(), 1);
    t.ask(Ask::danger("Remove it?", "Remove"));
    t.key("ctrl-enter");
    assert_eq!(ran.get(), 1, "the run is behind the question");
}

/// Half of the smallest Preferences window, which is what 200 % leaves of it (the scale itself belongs to the whole
/// process, tests beside this one too): the text scrolls, the title and the buttons stay in view.
#[gpui_kit::test]
fn the_buttons_stay_in_view_in_a_small_window(cx: &mut TestAppContext) {
    let mut t = page(cx);
    t.cx.simulate_resize(size(px(280.0), px(180.0)));
    let long = "A long text about what goes and what stays. ".repeat(40);
    t.ask(Ask::danger("Remove it?", "Remove").text(long));
    let bounds = |t: &mut Test<'_>, s: &'static str| t.cx.debug_bounds(s).unwrap();
    let (dialog, cancel, main) = (
        bounds(&mut t, "ask"),
        bounds(&mut t, "ask-cancel"),
        bounds(&mut t, "ask-main"),
    );
    assert!(
        dialog.top() >= px(0.0) && dialog.bottom() <= px(180.0) && dialog.right() <= px(280.0),
        "{dialog:?}"
    );
    for b in [cancel, main] {
        assert!(
            b.top() >= dialog.top() && b.bottom() <= dialog.bottom() && b.right() <= dialog.right(),
            "{b:?} in {dialog:?}"
        );
    }
    // There is nothing in the text for Tab to go to: the keys of a page move it.
    let scroll = t.held().0.follow.scroll.clone();
    let most = scroll.max_offset().y;
    t.key("pagedown");
    let first = scroll.offset().y;
    assert!(first < px(0.0) && first > -most, "{first:?} of {most:?}");
    t.key("end");
    assert_eq!(scroll.offset().y, -most);
    t.key("pagedown");
    assert_eq!(scroll.offset().y, -most, "no further than the end");
    t.key("home");
    assert_eq!(scroll.offset().y, px(0.0));
}

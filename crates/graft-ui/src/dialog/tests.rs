//! What every dialog keeps to: the keyboard stays inside, Escape cancels, Enter in a field saves, what was typed is not
//! lost without a question, the keyboard goes back, and the buttons stay in view in a small window.

use super::form::{Field, Form, FormView, Problem};
use super::{
    Ask, Held, Layers, asked, confirm, confirm_about, holds_window, is_open, layer, withdraw,
};
use crate::actions::ctx;
use crate::widgets::{ButtonKind, button};
use gpui_kit::component::Root;
use gpui_kit::{
    App, AppContext as _, ClickEvent, Context, Entity, FocusHandle, InteractiveElement as _,
    IntoElement, KeyDownEvent, KeyUpEvent, Keystroke, Modifiers, ParentElement as _, Render,
    StatefulInteractiveElement as _, Styled as _, Task, TestAppContext, VisualTestContext, Window,
    div, point, px, size,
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

#[gpui_kit::test]
fn a_click_beside_a_question_cancels_it_and_reaches_nothing(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let yes = t.ask(Ask::danger("Remove it?", "Remove").text("It goes for good."));
    let dialog = t.cx.debug_bounds("ask").unwrap();
    let inside = dialog.origin + point(px(4.0), px(4.0));
    t.cx.simulate_click(inside, Modifiers::default());
    t.draw();
    assert!(t.open(), "a click on the question itself is no answer");
    // Where a button lies behind it.
    t.click("behind");
    assert!(!t.open() && t.back());
    assert_eq!((yes.get(), t.pressed()), (0, 0));
}

/// A form is no question: a click beside it does not take away what stands in it.
#[gpui_kit::test]
fn a_click_beside_a_form_leaves_it(cx: &mut TestAppContext) {
    let mut t = page(cx);
    form(&mut t);
    t.click("behind");
    assert!(t.open() && t.inside());
    assert_eq!(t.pressed(), 0);
}

/// Enter asked, and is still down: the keyboard of the system sends it again and again.
#[gpui_kit::test]
fn a_key_held_from_before_answers_nothing(cx: &mut TestAppContext) {
    let mut t = page(cx);
    for key in ["enter", "space"] {
        let yes = t.ask(Ask::new("Install it?", "Install"));
        let keystroke = Keystroke::parse(key).unwrap();
        for _ in 0..3 {
            t.cx.simulate_event(KeyDownEvent {
                keystroke: keystroke.clone(),
                is_held: true,
                prefer_character_input: false,
            });
        }
        // X11 says it otherwise: the key comes up and goes down again at once, each time.
        for _ in 0..3 {
            t.cx.simulate_event(KeyUpEvent {
                keystroke: keystroke.clone(),
            });
            t.cx.simulate_event(KeyDownEvent {
                keystroke: keystroke.clone(),
                is_held: false,
                prefer_character_input: false,
            });
        }
        t.cx.simulate_event(KeyUpEvent { keystroke });
        t.draw();
        assert_eq!((yes.get(), t.open()), (0, true), "{key}");
        t.cx.executor()
            .advance_clock(graft_tokens::timing::KEY_REPEAT);
        t.key(key);
        assert_eq!((yes.get(), t.open()), (1, false), "a new press answers");
    }
}

/// A question with more than one answer, about something that changes and goes while it is open.
#[gpui_kit::test]
fn a_question_follows_what_it_is_about(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let (about, said) = (t.cx.new(|_| 3), Rc::new(Cell::new("")));
    let ask = |t: &mut Test<'_>| {
        let said = said.clone();
        t.cx.update(|window, cx| {
            confirm_about(&about, window, cx, move |n: &i32, _| {
                let (all, one) = (said.clone(), said.clone());
                (*n > 0).then(|| {
                    Ask::new(format!("Stop {n} runs?"), "Stop all")
                        .does(move |_, _| all.set("all"))
                        .or("one", "Stop one", move |_, _| one.set("one"))
                })
            })
        });
        t.draw();
    };
    let title = |t: &mut Test<'_>| t.cx.update(|window, cx| asked(window, cx)).map(|a| a.0);
    let set = |t: &mut Test<'_>, n: i32| {
        about.update(t.cx, |v, cx| {
            *v = n;
            cx.notify();
        });
        t.draw();
    };
    ask(&mut t);
    assert_eq!(title(&mut t).as_deref(), Some("Stop 3 runs?"));
    set(&mut t, 2);
    assert_eq!(title(&mut t).as_deref(), Some("Stop 2 runs?"));
    assert!(t.inside());
    t.click("ask-one");
    assert_eq!((said.get(), t.open(), t.back()), ("one", false, true));
    ask(&mut t);
    set(&mut t, 0);
    assert!(!t.open() && t.back(), "it is gone, and so is the question");
    ask(&mut t);
    assert!(!t.open(), "nothing to ask about");
    assert_eq!(said.get(), "one");
}

/// What a question is about goes while another one lies over it: the keyboard still finds its way back.
#[gpui_kit::test]
fn a_question_that_goes_under_another_one_leaves_it(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let about = t.cx.new(|_| true);
    t.cx.update(|window, cx| {
        confirm_about(&about, window, cx, |there: &bool, _| {
            there.then(|| Ask::new("First?", "Go"))
        })
    });
    t.draw();
    t.ask(Ask::new("Second?", "Go"));
    about.update(t.cx, |v, cx| {
        *v = false;
        cx.notify();
    });
    t.draw();
    assert_eq!(
        t.cx.update(|window, cx| asked(window, cx)).unwrap().0,
        "Second?"
    );
    t.key("escape");
    assert!(!t.open() && t.back());
    // Quit asks for itself: a question makes room, a form does not.
    t.ask(Ask::new("Third?", "Go"));
    t.cx.update(withdraw);
    t.draw();
    assert!(!t.open() && t.back());
    form(&mut t);
    t.cx.update(withdraw);
    assert!(t.open());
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

/// Words that end in a question mark and are not the title of a dialog, each with the reason why they may stand where
/// they stand. A title that is not written inside its `Ask::new` or `Dialog::new` is listed too.
const ELSEWHERE: &[(&str, &[&str])] = &[
    // The Assistant's questions in the chat: part of the talk, with what it wants to do around them.
    (
        "assistant/cards/ask.rs",
        &[
            "Download {what}?",
            "Download files?",
            "Set up Graft's Python parts?",
            "This run sends something out. Allow?",
            "This run sends something to {one}. Allow?",
            "This run sends something to {}. Allow?",
            "Install {name}?",
            "Answer with {agent}?",
            "Rename “{}” to “{}”?",
            "Move {title} to the trash?",
            "{yes} {name} into Graft's model folders?",
            "Delete @{name}?",
            "Remove {what} from @{name}?",
            "Replace {what} of @{name}?",
            "Start {count} runs?",
            "Cancel {yours}?",
            "Put other runs before {yours}?",
            "Free memory while your runs wait?",
        ],
    ),
    // It stopped by itself and offers to go on: nothing waits for an answer.
    ("assistant/transcript.rs", &["This is taking long. Go on?"]),
    (
        "assistant/panel.rs",
        &[
            "This is taking long. Go on?",
            "What would you like to make?",
        ],
    ),
    // Words written into the Assistant's box for the person.
    (
        "assistant/entry.rs",
        &["What does {NODE} do?", "Why did {who} fail?"],
    ),
    // A suggestion beside a word, and a heading.
    ("canvas/names.rs", &["Did you mean @{}?"]),
    ("models/side.rs", &["Already have models?"]),
    // The dialog's own question about what was typed in it.
    ("dialog.rs", &["Discard what you typed?"]),
    // Titles of dialogs, made before the dialog.
    (
        "assets_tab/page.rs",
        &[
            "Remove the other version of @{}?",
            "Remove {n} other versions of @{}?",
        ],
    ),
    (
        "assets_tab/share.rs",
        &[
            "This workflow uses 1 asset. Include it?",
            "This workflow uses {n} assets. Include them?",
        ],
    ),
    ("assets_tab/words.rs", &["Delete @{one}?", "Delete {}?"]),
    (
        "assistant/composer.rs",
        &[
            "Replace the answer to {said}?",
            "Replace the answer to “{}”?",
        ],
    ),
    ("assistant/models/list.rs", &["Move {} to the trash?"]),
    ("canvas/sockets.rs", &["Remove the {side} {}?"]),
    ("models/downloads/ask.rs", &["Download {}?"]),
    (
        "plugins/sections.rs",
        &[
            "{name} is installed: switch it to this version?",
            "Pin {name} at this version?",
            "Update {name} to this version?",
            "Install this plugin?",
        ],
    ),
    (
        "prefs/python.rs",
        &["Remove the old environment?", "Remove {} old environments?"],
    ),
    (
        "prefs/storage.rs",
        &[
            "Clear the kept results?",
            "Clear previews and unfinished files?",
        ],
    ),
    (
        "run_widget/state.rs",
        &[
            "Stop run {} of {total}, or all {n} that are left?",
            "Stop after run {}, or now?",
            "Stop the {n} runs that wait?",
            "Stop the {n} runs that are left?",
        ],
    ),
    ("runs/queue.rs", &["Remove {} from the history?"]),
    (
        "unsaved.rs",
        &[
            "Quit before the run is finished?",
            "Quit before {n} runs are finished?",
            "Save the changes to {first}?",
            "Save the changes to {n} workflows?",
            "Save the changes to {first} before quitting?",
            "Save the changes to {n} workflows before quitting?",
        ],
    ),
];

/// The questions written in a source file, without those of its tests and its comments, and whether each is the title of
/// a dialog right there.
fn questions(source: &str) -> Vec<(String, bool)> {
    let code = source
        .split("#[cfg(test)]\nmod tests {")
        .next()
        .unwrap_or_default();
    let code: Vec<&str> = code
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect();
    let code = code.join("\n");
    let mut found = Vec::new();
    for (end, _) in code.match_indices("?\"") {
        let Some(start) = code[..end].rfind('"') else {
            continue;
        };
        let words = &code[start + 1..=end];
        if !words.contains(' ') || words.contains('\n') {
            continue;
        }
        let before: String = code[..start]
            .chars()
            .rev()
            .filter(|c| !c.is_whitespace())
            .take(40)
            .collect();
        let before: String = before.chars().rev().collect();
        let opened = ["Ask::new(", "Ask::danger(", "Dialog::new("];
        let titled = opened.iter().any(|o| {
            let after = before.rsplit_once(o).map(|(_, after)| after);
            after.is_some_and(|a| {
                a.is_empty() || a == "format!(" || (*o == "Dialog::new(" && !a.contains(')'))
            })
        });
        found.push((words.to_owned(), titled));
    }
    found
}

fn sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap().flatten() {
        let (path, name) = (
            entry.path(),
            entry.file_name().to_string_lossy().into_owned(),
        );
        if path.is_dir() {
            if name != "tests" {
                sources(&path, out);
            }
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") && name != "demo.rs" {
            out.push(path);
        }
    }
}

/// A question before an action is the shared one ([`confirm`], [`confirm_about`]), in the middle of the window. A new
/// question written anywhere else ends up here: make it a dialog, or say in [`ELSEWHERE`] why it has to stand in its place.
#[gpui_kit::test]
fn no_question_is_built_past_the_dialog(_: &mut TestAppContext) {
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    sources(&src, &mut files);
    let (mut new, mut seen) = (Vec::new(), 0);
    for path in files {
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let known = ELSEWHERE
            .iter()
            .find(|(file, _)| *file == name)
            .map_or(&[][..], |(_, q)| *q);
        for (words, titled) in questions(&std::fs::read_to_string(&path).unwrap()) {
            seen += 1;
            if !titled && !known.contains(&words.as_str()) {
                new.push(format!("{name}: {words}"));
            }
        }
    }
    assert!(seen > 50, "only {seen} questions were found");
    assert!(
        new.is_empty(),
        "questions built past dialog.rs:\n{}",
        new.join("\n")
    );
    // It does catch one.
    let inline = "div().child(\"Remove this for good?\").child(button(\"yes\"))";
    assert_eq!(
        questions(inline),
        [("Remove this for good?".to_owned(), false)]
    );
}

/// Where the answers of the question in front stand.
fn answers(t: &mut Test<'_>, ids: &[&'static str]) -> Vec<gpui_kit::Bounds<gpui_kit::Pixels>> {
    ids.iter()
        .map(|id| t.cx.debug_bounds(id).unwrap_or_else(|| panic!("no {id}")))
        .collect()
}

fn four() -> Ask {
    Ask::new("Stop run 1, or all that are left?", "Stop This Run")
        .or("every", "Stop Every Run", |_, _| {})
        .or("all", "Stop All 256", |_, _| {})
}

#[gpui_kit::test]
fn many_answers_stand_one_below_the_other_with_the_main_one_first(cx: &mut TestAppContext) {
    let mut t = page(cx);
    t.ask(four());
    let at = answers(&mut t, &["ask-main", "ask-all", "ask-every", "ask-cancel"]);
    for pair in at.windows(2) {
        assert!(pair[0].bottom() < pair[1].top(), "{at:?}");
        assert_eq!(
            (pair[0].left(), pair[0].size.width),
            (pair[1].left(), pair[1].size.width)
        );
    }
    // Tab goes the way the eye does.
    t.key("tab");
    t.key("enter");
    assert!(!t.open());
}

#[gpui_kit::test]
fn a_few_answers_stand_side_by_side_while_they_fit_on_a_line(cx: &mut TestAppContext) {
    let mut t = page(cx);
    let ask = || {
        Ask::new("Replace the answer?", "Replace").or("take-back", "Undo and Replace", |_, _| {})
    };
    t.ask(ask());
    let at = answers(&mut t, &["ask-cancel", "ask-take-back", "ask-main"]);
    assert!(
        at.windows(2)
            .all(|p| p[0].top() == p[1].top() && p[0].right() < p[1].left()),
        "{at:?}"
    );

    t.key("escape");
    t.cx.simulate_resize(size(px(240.0), px(600.0)));
    t.ask(ask());
    let at = answers(&mut t, &["ask-main", "ask-take-back", "ask-cancel"]);
    assert!(at.windows(2).all(|p| p[0].bottom() < p[1].top()), "{at:?}");
}

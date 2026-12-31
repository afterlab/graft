//! How the panel is laid out: the room at the end, the newest question at the top, and the attachments.

use super::*;
use gpui_kit::{Bounds, Pixels};

fn area(w: &mut Window, name: &'static str) -> Bounds<Pixels> {
    w.cx.run_until_parked();
    let found = w.cx.debug_bounds(name);
    found.unwrap_or_else(|| panic!("{name} is not drawn"))
}

/// The room between the last line and the message box.
fn room(w: &mut Window) -> Pixels {
    area(w, "assistant-view").bottom() - area(w, "assistant-end").top()
}

fn lines(n: usize) -> String {
    let all: Vec<String> = (0..n).map(|i| format!("{i}. a line of the list")).collect();
    all.join("\n")
}

#[gpui_kit::test]
fn the_last_line_never_stands_on_the_box(cx: &mut TestAppContext) {
    let scripts = vec![
        script(
            "slowly",
            vec![slow(Step::say(&format!("{}\n{LONG}", lines(80))))],
        ),
        script("", vec![Step::say(&lines(80))]),
    ];
    let mut w = Window::open("room", scripts, cx);
    w.ask("a list");
    w.ended();
    let least = px(tk::chat::ROOM_LEAST);
    let wide = room(&mut w);
    assert!(wide > least && wide <= px(tk::chat::ROOM_MOST), "{wide:?}");
    // The box grows: the end moves up with it.
    w.write("one");
    for _ in 0..4 {
        w.keys("shift-enter");
    }
    let grown = room(&mut w);
    assert!(grown >= least, "{grown:?} over a box of five lines");
    // A low window.
    w.cx.simulate_resize(size(px(1600.0), px(420.0)));
    w.cx.run_until_parked();
    let low = room(&mut w);
    assert!(low >= least && low < wide, "{low:?} in a low window");
}

#[gpui_kit::test]
fn the_newest_question_stands_at_the_top_and_its_answer_grows_below(cx: &mut TestAppContext) {
    let scripts = vec![
        script("more", vec![slow(Step::say(LONG))]),
        script("", vec![Step::say(&lines(80))]),
    ];
    let mut w = Window::open("top", scripts, cx);
    w.ask("a list");
    w.ended();
    w.ask("more");
    w.until("a word", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    let from_top =
        |w: &mut Window| area(w, "assistant-newest").top() - area(w, "assistant-view").top();
    let at = from_top(&mut w);
    assert!(at.abs() <= px(1.0), "the question is {at:?} below the top");
    w.until("more words", |p| {
        last(p).is_some_and(|t| text(t).contains("twenty"))
    });
    assert_eq!(from_top(&mut w), at, "the answer grew and nothing moved");
    w.ended();
    assert_eq!(from_top(&mut w), at, "nor at its end");
}

#[gpui_kit::test]
fn attachments_are_walked_and_removed_with_the_keyboard(cx: &mut TestAppContext) {
    let mut w = Window::open("tiles", vec![script("", vec![Step::say("Yes.")])], cx);
    let put = |name: &str, text: &str| {
        let path = w.dir.0.join(name);
        std::fs::write(&path, text).expect("a file");
        path
    };
    let files = vec![
        put("a.png", "a"),
        put("b.png", "b"),
        put("c.py", "steps = 20"),
        put("d.mp4", ""),
    ];
    w.act(|p, _, cx| p.add_pictures(files, cx));
    let held = |w: &mut Window| w.read(|p| (p.composer.pictures.len(), p.composer.files.len()));
    assert_eq!(held(&mut w), (2, 1));
    let said = w.read(|p| p.composer.strip.refused.as_ref().map(|r| r.says.clone()));
    assert!(said.is_some_and(|s| s.starts_with("d.mp4 is a video")));
    // With words in the box Backspace is the box's.
    w.write("x");
    w.keys("backspace");
    assert!(w.in_box());
    w.keys("backspace");
    assert!(!w.in_box(), "in an empty box it goes to the last tile");
    w.keys("backspace");
    assert_eq!(held(&mut w), (2, 0));
    // The large view, and back to the tile.
    w.keys("left enter");
    assert_eq!(w.read(|p| p.look.as_ref().map(|l| l.at)), Some(0));
    w.keys("right");
    assert_eq!(w.read(|p| p.look.as_ref().map(|l| l.at)), Some(1));
    w.keys("escape delete");
    assert!(w.read(|p| p.look.is_none()));
    assert_eq!(held(&mut w), (1, 0));
    w.keys("escape");
    assert!(w.in_box());
}

#[gpui_kit::test]
fn a_picture_that_is_gone_is_said_before_sending(cx: &mut TestAppContext) {
    let mut w = Window::open("gone-file", vec![script("", vec![Step::say("Yes.")])], cx);
    let path = w.dir.0.join("cat.png");
    std::fs::write(&path, "x").expect("a file");
    let notes = w.dir.0.join("notes.txt");
    std::fs::write(&notes, "four cats").expect("a file");
    w.act(|p, _, cx| p.add_pictures(vec![path.clone(), notes], cx));
    std::fs::remove_file(&path).expect("gone");
    w.ask("look");
    assert_eq!(w.in_the_box(), "look", "nothing was sent");
    let said = w.read(|p| p.composer.strip.refused.as_ref().map(|r| r.says.clone()));
    assert_eq!(said.as_deref(), Some("cat.png is gone. Remove it to send."));
    std::fs::write(&path, "x").expect("back again");
    w.keys("enter");
    w.ended();
    let sent = w.last().draft;
    assert_eq!(
        (sent.pictures.len(), sent.files[0].text.as_str()),
        (1, "four cats")
    );
}

#[gpui_kit::test]
fn a_second_message_does_not_replace_the_one_that_waits(cx: &mut TestAppContext) {
    let scripts = vec![
        script("second", vec![Step::say("Both.")]),
        script("", vec![slow(Step::say(LONG))]),
    ];
    let mut w = Window::open("queue", scripts, cx);
    w.ask("first");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    w.ask("second");
    w.ask("third");
    let next = w.read(|p| p.shown.as_ref().and_then(|s| s.next.clone()));
    assert_eq!(next.map(|d| d.text).as_deref(), Some("second\n\nthird"));
}

#[gpui_kit::test]
fn results_dropped_on_the_panel_are_attached_and_nowhere_else(cx: &mut TestAppContext) {
    let mut w = Window::open("drop", vec![script("", vec![Step::say("Yes.")])], cx);
    let path = w.dir.0.join("out.png");
    std::fs::write(&path, "x").expect("a file");
    let drop = |w: &mut Window, over: bool| {
        let (panel, files) = (w.panel.clone(), vec![path.clone()]);
        w.cx.update(|window, cx| {
            if over {
                panel.update(cx, |p, cx| p.drag_over(Some(&files), cx));
            }
            crate::assistant::drop_results(files, window, cx)
        })
    };
    assert!(!drop(&mut w, false), "let go over the canvas");
    assert!(w.read(|p| p.composer.pictures.is_empty()));
    assert!(drop(&mut w, true));
    assert_eq!(w.read(|p| p.composer.pictures.clone()), [path.clone()]);
    assert!(w.read(|p| p.dragged.is_none()) && w.in_box());
}

#[gpui_kit::test]
fn the_model_list_gives_the_keyboard_back(cx: &mut TestAppContext) {
    let mut w = Window::open("list", vec![script("", vec![Step::say("Yes.")])], cx);
    // Until then there is a grey shape in place of the button, and no list.
    w.until("the model", |p| p.model.is_some());
    let hub = w.read(|p| p.hub.clone());
    hub.update_in(w.cx, |h, window, cx| h.open_picker(window, cx));
    w.cx.run_until_parked();
    assert!(!w.in_box(), "the search field has it");
    w.keys("down pagedown home end escape");
    assert!(hub.read_with(w.cx, |h, _| h.picker.is_none()));
    assert!(w.in_box());
}

#[gpui_kit::test]
fn a_panel_that_becomes_wide_lists_the_chats(cx: &mut TestAppContext) {
    use crate::arrangement::PanelMove;
    use gpui_kit::component::dock::DockPlacement::Bottom;
    let mut w = Window::open("wide", vec![script("", vec![Step::say("Yes.")])], cx);
    let shell = w.shell.clone();
    shell.update_in(w.cx, |s, window, cx| {
        let to = PanelMove::To(Bottom, None);
        s.move_panel(crate::panels::PanelKind::Assistant, to, window, cx)
    });
    w.cx.run_until_parked();
    assert!(w.read(|p| p.wide() && p.list_shown()));
    w.until("the list", |p| p.history.heads.is_some());
}

#[gpui_kit::test]
fn attachments_leave_room_in_a_low_panel(cx: &mut TestAppContext) {
    let mut w = Window::open("low", vec![script("", vec![Step::say(&lines(20))])], cx);
    w.ask("a list");
    w.ended();
    let path = w.dir.0.join("a.py");
    std::fs::write(&path, "steps = 20").expect("a file");
    w.cx.simulate_resize(size(px(1600.0), px(340.0)));
    w.cx.run_until_parked();
    let without = area(&mut w, "assistant-view").size.height;
    w.act(|p, _, cx| p.add_pictures(vec![path], cx));
    let with = area(&mut w, "assistant-view").size.height;
    let tile = px(48.0);
    assert!(
        with > px(0.0) && without - with < tile,
        "{without:?} to {with:?}"
    );
}

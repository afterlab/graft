//! The list of chats: switching while an answer goes on, a draft per chat, the list beside a wide panel and over a
//! narrow one, renaming and deleting, a chat whose workflow is gone.

use super::*;
use gpui_kit::component::dock::DockPlacement;
use graft_assistant::chats::Draft;

impl Window<'_> {
    /// The right sidebar, and with it the Assistant, this wide.
    fn panel_width(&mut self, width: f32) {
        let area = self.shell.read_with(self.cx, |s, _| s.area().clone());
        area.update_in(self.cx, |a, window, cx| {
            a.set_dock_size(DockPlacement::Right, px(width), window, cx)
        });
        self.cx.run_until_parked();
        // The panel learns its width when it is drawn.
        self.cx.executor().advance_clock(tk::chat::EVERY);
        self.cx.run_until_parked();
    }

    /// The rows of the list as they would be drawn.
    fn listed(&mut self) -> Vec<(String, String, String, String)> {
        self.panel.read_with(self.cx, |p, cx| p.listed(cx))
    }

    fn chat(&mut self) -> String {
        self.read(|p| p.talk.as_ref().map(|t| t.chat_id()))
            .expect("a chat")
    }

    /// Lets everything go on until this holds; fails after 20 s.
    #[track_caller]
    fn wait(&mut self, what: &str, holds: impl Fn(&mut Self) -> bool) {
        let began = Instant::now();
        while !holds(self) {
            assert!(began.elapsed().as_secs() < 20, "{what}");
            std::thread::sleep(Duration::from_millis(4));
            self.cx.executor().advance_clock(tk::chat::WATCH);
            self.cx.run_until_parked();
        }
    }

    fn open_list(&mut self) {
        self.act(|p, _, cx| p.toggle_history(cx));
        self.until("the chats", |p| p.history_titles().is_some());
    }

    /// Opens a chat from the list and waits until it is on screen.
    fn pick(&mut self, id: &str) {
        let head = self.read(|p| {
            let assistant = p.assistant.clone().expect("an assistant");
            assistant.chats("").into_iter().find(|h| h.id == id)
        });
        let head = head.expect("a stored chat");
        self.act(|p, _, cx| p.open_from_history(&head, cx));
        let id = id.to_owned();
        self.until("the chat", move |p| {
            p.talk.as_ref().is_some_and(|t| t.chat_id() == id)
        });
    }
}

#[gpui_kit::test]
fn new_chat_during_an_answer_leaves_it_answering_in_its_own_chat(cx: &mut TestAppContext) {
    let mut w = Window::open("new", vec![script("", vec![slow(Step::say(LONG))])], cx);
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    let first = w.read(|p| p.talk.clone()).expect("a chat");
    w.act(|p, window, cx| p.new_chat(window, cx));
    assert!(
        w.read(|p| p.rows.is_empty() && !p.running()),
        "an empty chat at once"
    );
    assert!(w.in_box());
    assert!(first.is_running(), "the answer goes on");
    // At the top of the list, and the one that answers says so.
    w.open_list();
    let rows = w.listed();
    assert_eq!(rows.len(), 2, "{rows:?}");
    assert_eq!(
        (rows[0].0.as_str(), rows[0].2.as_str()),
        ("This workflow", "New chat")
    );
    assert_eq!(rows[1].2, "count");
    assert!(rows[1].3.ends_with(" · Answering"), "{rows:?}");
    // It ends by itself; its row says when, and a click shows it whole.
    w.wait("the answer", |_| !first.is_running());
    w.wait("its row", |w| !w.listed()[1].3.contains("Answering"));
    w.pick(&first.chat_id());
    assert!(
        !w.read(|p| p.history.open),
        "the list over the chat closes after a pick"
    );
    assert_eq!(w.last().end, Some(End::Answered));
    assert!(text(&w.last()).starts_with("one two three"));
}

#[gpui_kit::test]
fn switching_back_shows_the_answer_as_it_goes_on(cx: &mut TestAppContext) {
    let mut w = Window::open("back", vec![script("", vec![slow(Step::say(LONG))])], cx);
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    let first = w.chat();
    w.act(|p, window, cx| p.new_chat(window, cx));
    w.open_list();
    w.pick(&first);
    assert!(w.read(|p| p.running()), "still answering");
    w.ended();
    assert_eq!(text(&w.last()), LONG);
}

#[gpui_kit::test]
fn each_chat_keeps_its_own_draft(cx: &mut TestAppContext) {
    let mut w = Window::open("drafts", vec![script("", vec![Step::say("Yes.")])], cx);
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    w.ask("first chat");
    w.ended();
    let first = w.chat();
    // Text, a node named with @ and a picture, not sent.
    w.write("Change @");
    w.keys("enter");
    let picture = w.dir.0.join("look.png");
    w.act(|p, _, cx| {
        p.composer.pictures.push(picture.clone());
        cx.notify();
    });
    let kept = w.panel.read_with(w.cx, |p, cx| p.draft(cx));
    assert_eq!((kept.nodes.len(), kept.pictures.len()), (1, 1), "{kept:?}");
    w.act(|p, window, cx| p.new_chat(window, cx));
    assert_eq!(
        w.panel.read_with(w.cx, |p, cx| p.draft(cx)),
        Draft::default()
    );
    w.ask("second chat");
    w.ended();
    w.write("second draft");
    let second = w.chat();
    w.open_list();
    w.pick(&first);
    assert_eq!(w.panel.read_with(w.cx, |p, cx| p.draft(cx)), kept);
    w.open_list();
    w.pick(&second);
    assert_eq!(w.in_the_box(), "second draft");
}

#[gpui_kit::test]
fn the_list_stands_beside_a_wide_panel_and_opens_over_a_narrow_one(cx: &mut TestAppContext) {
    let mut w = Window::open("beside", vec![script("", vec![Step::say("Yes.")])], cx);
    w.ask("first chat");
    w.ended();
    w.act(|p, window, cx| p.new_chat(window, cx));
    w.ask("second chat");
    w.ended();
    // Narrow: the clock button opens it over the chat.
    w.panel_width(400.0);
    assert!(w.read(|p| !p.wide() && !p.list_shown()));
    w.open_list();
    assert!(w.read(|p| p.history.open && p.list_shown()));
    let titles: Vec<String> = w.listed().into_iter().map(|r| r.2).collect();
    assert_eq!(titles, ["second chat", "first chat"]);
    // Wide: beside the chat, and it stays after a pick.
    w.panel_width(900.0);
    assert!(w.read(|p| p.wide() && p.beside() && p.list_shown()));
    w.until("the chats", |p| p.history_titles().is_some());
    let first = w.read(|p| {
        let assistant = p.assistant.clone().expect("an assistant");
        assistant
            .chats("")
            .into_iter()
            .find(|h| h.title == "first chat")
            .map(|h| h.id)
    });
    w.pick(&first.expect("the first chat"));
    assert!(w.read(|p| p.beside()), "it stays beside the chat");
    // Folded away and wider: both are kept for the next start.
    let (least, most) = (
        f32::from(crate::theme::px_size(tk::Size::ChatThreadsMin)),
        f32::from(crate::theme::px_size(tk::Size::ChatThreadsMax)),
    );
    w.act(|p, _, cx| p.drag_divider(px(100_000.0), cx));
    assert_eq!(
        w.read(|p| p.history.side.width),
        most,
        "never over its most"
    );
    w.act(|p, _, cx| {
        p.drag_divider(px(0.0), cx);
        p.drop_divider();
    });
    assert_eq!(
        w.read(|p| p.history.side.width),
        least,
        "never under its least"
    );
    w.act(|p, _, cx| p.toggle_history(cx));
    assert!(w.read(|p| !p.beside() && !p.list_shown()));
    let kept = super::super::history::Side::load(&w.dir.0.join("ui").join("chats.json"));
    assert!(!kept.open);
    assert_eq!(kept.width, w.read(|p| p.history.side.width));
    w.act(|p, _, cx| p.toggle_history(cx));
    assert!(w.read(|p| p.beside()));
}

#[gpui_kit::test]
fn escape_closes_the_list_of_a_narrow_panel_and_nothing_else(cx: &mut TestAppContext) {
    let mut w = Window::open("escape", vec![script("", vec![slow(Step::say(LONG))])], cx);
    w.panel_width(400.0);
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    w.open_list();
    assert!(w.read(|p| p.list_shown() && !p.wide()));
    w.keys("escape");
    assert!(w.read(|p| !p.history.open), "Escape closes it");
    assert!(w.read(|p| p.running()), "and the answer goes on");
    assert!(w.in_box(), "the box has the keyboard again");
    // A second Escape is the box's own.
    w.keys("escape");
    w.until("stopped", |p| !p.running());
    // After a name was left, the list still closes.
    w.open_list();
    let head = w.read(|p| {
        let assistant = p.assistant.clone().expect("an assistant");
        assistant.chats("").remove(0)
    });
    w.act(|p, window, cx| p.start_rename(&head, window, cx));
    w.keys("escape");
    assert!(w.read(|p| p.renaming().is_none() && p.history.open));
    w.keys("escape");
    assert!(w.read(|p| !p.history.open));
}

#[gpui_kit::test]
fn a_chat_is_renamed_in_place_and_escape_leaves_its_name(cx: &mut TestAppContext) {
    let mut w = Window::open("rename", vec![script("", vec![Step::say("Yes.")])], cx);
    w.ask("old name");
    w.ended();
    w.open_list();
    let head = w.read(|p| {
        let assistant = p.assistant.clone().expect("an assistant");
        assistant.chats("").remove(0)
    });
    w.act(|p, window, cx| p.start_rename(&head, window, cx));
    w.keys("ctrl-a");
    w.write("not kept");
    w.keys("escape");
    assert!(w.read(|p| p.renaming().is_none()), "Escape leaves");
    assert!(w.read(|p| p.history.open), "and the list stays");
    w.wait("the list", |w| w.listed().iter().any(|r| r.2 == "old name"));
    // The name is selected: typing replaces it.
    w.act(|p, window, cx| p.start_rename(&head, window, cx));
    w.write("new name");
    w.keys("enter");
    assert!(w.read(|p| p.renaming().is_none()));
    w.wait("the new name", |w| {
        w.listed().iter().any(|r| r.2 == "new name")
    });
    assert_eq!(
        w.read(|p| p.shown.as_ref().map(|s| s.chat.head.title.clone())),
        Some("new name".into())
    );
}

#[gpui_kit::test]
fn deleting_asks_stops_an_answer_and_shows_the_newest_other_chat(cx: &mut TestAppContext) {
    let scripts = vec![
        script("count", vec![slow(Step::say(LONG))]),
        script("", vec![Step::say("Yes.")]),
    ];
    let mut w = Window::open("delete", scripts, cx);
    w.ask("zero");
    w.ended();
    let zero = w.chat();
    w.act(|p, window, cx| p.new_chat(window, cx));
    w.ask("one");
    w.ended();
    let one = w.chat();
    w.act(|p, window, cx| p.new_chat(window, cx));
    w.ask("count");
    w.until("text", |p| last(p).is_some_and(|t| !text(t).is_empty()));
    let counting = w.read(|p| p.talk.clone()).expect("a chat");
    w.act(|p, window, cx| p.new_chat(window, cx));
    w.open_list();
    // One that answers: the question says it is stopped first.
    let id = counting.chat_id();
    w.act(|p, window, cx| p.ask_delete(&id, window, cx));
    let (title, text) = w.asked().expect("a question");
    assert_eq!(title, "Stop and remove the chat “count”?");
    assert!(text[0].starts_with("It is answering now"), "{text:?}");
    assert!(counting.is_running(), "nothing happened yet");
    w.press("ask-main");
    w.wait("stopped", |_| !counting.is_running());
    assert_eq!(
        counting
            .snapshot()
            .chat
            .turns()
            .next_back()
            .and_then(|t| t.end.clone()),
        Some(End::Stopped)
    );
    w.wait("gone from the list", |w| {
        !w.listed().iter().any(|r| r.2 == "count")
    });
    assert!(w.read(|p| p.rows.is_empty()), "the chat on screen stays");
    // The open one: the newest other chat of the workflow comes.
    w.pick(&one);
    w.act(|p, window, cx| p.ask_delete(&one, window, cx));
    assert_eq!(w.asked().unwrap().0, "Remove the chat “one”?");
    w.press("ask-cancel");
    assert_eq!(w.chat(), one, "no is no");
    w.act(|p, window, cx| p.ask_delete(&one, window, cx));
    // It goes some other way meanwhile: the question goes with it.
    w.act(|p, _, cx| p.delete(&one, cx));
    w.until("the list without it", |p| {
        p.history_titles()
            .is_some_and(|t| !t.iter().any(|t| t == "one"))
    });
    assert!(w.asked().is_none());
    assert_eq!(w.chat(), zero);
    assert_eq!(w.last().draft.text, "zero");
    w.act(|p, _, cx| p.delete(&zero, cx));
    assert!(w.read(|p| p.rows.is_empty()), "then a new empty one");
    w.open_list();
    let titles = |w: &mut Window| -> Vec<String> { w.listed().into_iter().map(|r| r.2).collect() };
    w.wait("only the new chat", |w| titles(w) == ["New chat"]);
}

#[gpui_kit::test]
fn a_chat_of_another_workflow_opens_its_tab_and_one_whose_workflow_is_gone_is_read_only(
    cx: &mut TestAppContext,
) {
    let mut w = Window::open("gone", vec![script("", vec![Step::say("Yes.")])], cx);
    w.canvas.update(w.cx, |c, cx| c.add_a_text_for_test(cx));
    w.cx.run_until_parked();
    w.ask("in the first");
    w.ended();
    let first = w.chat();
    let tab = w.canvas.read_with(w.cx, |c, _| c.workflows()[0].uid);
    w.canvas.update(w.cx, |c, cx| {
        c.open_workflow(graft_graph::GraphDoc::new("second"), None, cx)
    });
    w.cx.run_until_parked();
    assert_ne!(w.chat(), first);
    // Its workflow is open in another tab: that tab comes, with the chat.
    w.open_list();
    w.pick(&first);
    let active = w.canvas.read_with(w.cx, |c, _| {
        c.workflows().into_iter().find(|t| t.active).map(|t| t.uid)
    });
    assert_eq!(active, Some(tab));
    assert!(!w.read(|p| p.shown.as_ref().is_some_and(|s| s.read_only)));
    // A chat whose workflow was never saved and is not open: here, read-only, until it goes on here.
    let id = uuid::Uuid::now_v7().to_string();
    let file = w
        .dir
        .0
        .join("assistant")
        .join("chats")
        .join(format!("{id}.jsonl"));
    let head = json!({"version": 1, "id": id, "graph": "gone-graph", "workflow": "Gone", "title": "About a lost one",
        "created": "2026-12-20T10:00:00Z", "updated": "2026-12-20T10:00:00Z"});
    let turn = json!({"entry": "turn", "id": "t-gone", "draft": {"text": "About a lost one", "pictures": [], "nodes": []},
        "model": "Qwen3.5 9B", "parts": [{"part": "text", "text": "It was here."}], "end": {"end": "answered"},
        "changes": 0, "tokens": 0, "writing_seconds": 0.0});
    std::fs::write(&file, format!("{head}\n{turn}\n")).expect("a chat file");
    w.pick(&id);
    let s = w.read(|p| p.shown.clone()).expect("shown");
    assert!(s.read_only);
    assert_eq!(text(&w.last()), "It was here.");
    w.act(|p, _, cx| p.continue_here(cx));
    let graph = w.canvas.read_with(w.cx, |c, _| c.names().doc.id.clone());
    let s = w.read(|p| p.shown.clone()).expect("shown");
    assert!(!s.read_only);
    assert_eq!(s.chat.head.graph, graph);
    w.ask("and now?");
    w.ended();
    assert_eq!(text(&w.last()), "Yes.");
}

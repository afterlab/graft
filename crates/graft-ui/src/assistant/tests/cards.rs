//! The cards, the history and the ways into the chat, in the real window over a real engine.

use super::*;
use graft_core::{ApprovalKind, ApprovalRequest};
use graft_graph::Origin;

fn download() -> Step {
    Step::call(
        "download_models",
        json!({"plugin": "graft.detect", "model": "birefnet"}),
    )
}

/// What the window's dialog asks now, and what the chat asks.
fn asked(w: &mut Window) -> (Option<String>, Option<String>) {
    let center = w.shell.read_with(w.cx, |s, _| s.approvals().clone());
    let dialog = center.read_with(w.cx, |c, _| c.first().map(|r| r.id.clone()));
    (dialog, w.read(|p| p.asking()))
}

/// The status bar's button for the Assistant.
fn press_button(w: &mut Window) {
    let shell = w.shell.clone();
    shell.update_in(w.cx, |s, window, cx| {
        s.press_panel(crate::panels::PanelKind::Assistant, window, cx)
    });
    w.cx.run_until_parked();
}

fn open(w: &mut Window) -> bool {
    let shell = w.shell.clone();
    shell
        .read_with(w.cx, |s, cx| {
            s.shown_panel(gpui_kit::component::dock::DockPlacement::Right, cx)
        })
        .is_some_and(|k| k == crate::panels::PanelKind::Assistant)
}

#[gpui_kit::test]
fn a_question_is_asked_once_in_the_chat_or_in_the_dialog(cx: &mut TestAppContext) {
    let steps = vec![download(), Step::say("It is on its way.")];
    let mut w = Window::open("once", vec![script("", steps)], cx);
    w.ask("get the model");
    w.until("a question", |p| p.asking().is_some());
    // Give the dialog the time it takes to look at a question; a remembered answer would settle it first.
    w.cx.executor()
        .advance_clock(tk::timing::DEV_FEED_INTERVAL * 3);
    w.cx.run_until_parked();
    let (dialog, chat) = asked(&mut w);
    assert!(open(&mut w) && chat.is_some(), "the chat has it");
    assert_eq!(dialog, None, "and the dialog leaves it alone");
    assert!(w.kinds().contains(&Kind::Question));
    // The panel is closed: the question has to be somewhere, and it is the dialog.
    press_button(&mut w);
    assert!(!open(&mut w));
    let (dialog, chat) = asked(&mut w);
    assert_eq!(
        dialog, chat,
        "the dialog asks it now, and it is the same question"
    );
    assert!(dialog.is_some());
    // Open again: back in the chat, and not in both.
    press_button(&mut w);
    assert!(open(&mut w));
    let (dialog, chat) = asked(&mut w);
    assert!(chat.is_some() && dialog.is_none(), "{dialog:?} {chat:?}");
    // The answer comes from the card; one line stays, and the box has the keyboard again.
    let id = chat.expect("a question");
    w.act(|p, _, cx| p.answer(&id, false, false, "You did not allow the download", cx));
    w.ended();
    assert_eq!(asked(&mut w), (None, None), "neither asks any more");
    assert!(w.kinds().contains(&Kind::Answered), "{:?}", w.kinds());
    assert!(w.in_box(), "the keyboard went back to the box");
}

#[gpui_kit::test]
fn the_question_of_another_agent_still_opens_the_dialog(cx: &mut TestAppContext) {
    let mut w = Window::open("other", vec![script("", vec![Step::say("Yes.")])], cx);
    assert!(open(&mut w));
    let engine = w
        .read(|p| p.bridge.clone())
        .read_with(w.cx, |b, _| b.engine().cloned())
        .expect("an engine");
    let request = ApprovalRequest {
        id: "other-agent".into(),
        kind: ApprovalKind::SideEffect {
            node: "Post to a web hook".into(),
            effect: "network".into(),
            sites: Vec::new(),
            files: Vec::new(),
            at_run: false,
        },
        origin: Origin::Mcp {
            client: "codex".into(),
        },
        summary: "Send the picture".into(),
        details: Default::default(),
    };
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("a runtime");
        rt.block_on(graft_core::EngineApi::request_approval(&*engine, request))
            .ok();
    });
    let began = Instant::now();
    let center = w.shell.read_with(w.cx, |s, _| s.approvals().clone());
    while center.read_with(w.cx, |c, _| c.first().is_none()) {
        assert!(began.elapsed().as_secs() < 20, "the dialog never asked");
        std::thread::sleep(Duration::from_millis(4));
        w.cx.executor().advance_clock(tk::timing::DEV_FEED_INTERVAL);
        w.cx.run_until_parked();
    }
    // The chat is open and idle: it is not its question.
    assert_eq!(asked(&mut w), (Some("other-agent".into()), None));
}

#[gpui_kit::test]
fn every_way_in_fills_the_box_and_sends_nothing(cx: &mut TestAppContext) {
    let steps = vec![add("n_fox"), Step::say("Done.")];
    let mut w = Window::open("entries", vec![script("", steps)], cx);
    w.ask("Add a text");
    w.ended();
    let turns = |w: &mut Window| w.read(|p| p.shown.as_ref().map_or(0, |s| s.chat.turns().count()));
    let before = turns(&mut w);
    let dispatch = |w: &mut Window, ask: super::super::Ask| {
        w.cx.update(|window, cx| super::super::ask(ask, window, cx));
        w.cx.run_until_parked();
    };
    use super::super::Ask;
    for (ask, said) in [
        (Ask::install(), "Install what this workflow needs"),
        (Ask::last_error(), "Fix the last error"),
        (
            Ask::about_error(None, "Sampler", "Out of memory"),
            "Why did Sampler fail? It said: Out of memory",
        ),
    ] {
        // Each starts from a closed panel and an empty box.
        w.act(|p, window, cx| p.fill(Default::default(), window, cx));
        if open(&mut w) {
            press_button(&mut w);
        }
        assert!(!open(&mut w));
        dispatch(&mut w, ask);
        assert!(open(&mut w), "the panel opens for {said}");
        assert_eq!(w.in_the_box(), said);
        assert!(w.in_box(), "with the cursor in the box");
        assert_eq!(turns(&mut w), before, "and nothing is sent: {said}");
    }
    // A node is named with the title it has on the canvas, as a chip.
    w.act(|p, window, cx| p.fill(Default::default(), window, cx));
    dispatch(&mut w, Ask::about_node("n_fox"));
    let box_now = w.panel.read_with(w.cx, |p, cx| p.draft(cx));
    assert!(
        box_now.text.starts_with("What does @") && box_now.text.ends_with(" do?"),
        "{}",
        box_now.text
    );
    assert_eq!(box_now.nodes, ["n_fox"]);
    // What the user had written stays; the ask comes under it.
    w.act(|p, window, cx| p.fill("my own words".into(), window, cx));
    dispatch(&mut w, Ask::install());
    assert_eq!(
        w.in_the_box(),
        "my own words\nInstall what this workflow needs"
    );
    assert_eq!(turns(&mut w), before);
}

#[gpui_kit::test]
fn the_help_menu_and_the_start_screen_have_the_way_in(cx: &mut TestAppContext) {
    let _w = Window::open("menu", vec![script("", vec![Step::say("Yes.")])], cx);
    let menus = crate::menus::menus(&[], crate::menus::RunState::default());
    let help = menus
        .iter()
        .find(|m| m.name == "Help")
        .expect("a Help menu");
    let names: Vec<String> = help
        .items
        .iter()
        .filter_map(|i| match i {
            gpui_kit::MenuItem::Action { name, .. } => Some(name.to_string()),
            _ => None,
        })
        .collect();
    assert!(names.iter().any(|n| n == "Ask the Assistant"), "{names:?}");
}

#[gpui_kit::test]
fn earlier_chats_are_read_listed_renamed_opened_and_deleted(cx: &mut TestAppContext) {
    let scripts = vec![
        script("second", vec![Step::say("Two.")]),
        script("", vec![Step::say("One.")]),
    ];
    let mut w = Window::open("history", scripts, cx);
    w.ask("first words");
    w.ended();
    w.act(|p, window, cx| p.new_chat(window, cx));
    w.ask("second words");
    w.ended();
    let first = w.read(|p| p.talk.clone()).expect("a talk").chat_id();
    // The list is read away from the window: grey shapes first, then the chats, the newest on top.
    w.act(|p, _, cx| {
        p.toggle_history(cx);
        assert!(
            p.history_titles().is_none(),
            "grey shapes while the files are read"
        );
    });
    w.until("the chats", |p| p.history_titles().is_some());
    assert_eq!(
        w.read(|p| p.history_titles()).expect("read"),
        ["second words", "first words"]
    );
    // Rename: the field opens with the name, and the new one is kept.
    let (assistant, graph) = w.read(|p| {
        (
            p.assistant.clone().expect("an assistant"),
            p.shown
                .as_ref()
                .map(|s| s.chat.head.graph.clone())
                .unwrap_or_default(),
        )
    });
    let heads = assistant.chats(&graph);
    let older = heads
        .iter()
        .find(|h| h.title == "first words")
        .expect("the first chat")
        .clone();
    w.act(|p, window, cx| p.start_rename(&older, window, cx));
    let field = w.read(|p| p.renaming()).expect("a field");
    assert_eq!(
        field.read_with(w.cx, |f, _| f.value().to_string()),
        "first words"
    );
    assistant
        .rename_chat(&older.id, "A better name")
        .expect("renamed");
    assert!(
        assistant
            .chats(&graph)
            .iter()
            .any(|h| h.title == "A better name")
    );
    // Open it: it is in the chat now.
    let head = assistant
        .chats(&graph)
        .into_iter()
        .find(|h| h.id == older.id)
        .expect("still there");
    w.act(|p, _, cx| p.open_from_history(&head, cx));
    w.until("the chat", |p| {
        p.shown.as_ref().is_some_and(|s| s.chat.head.id == older.id)
    });
    assert!(!w.read(|p| p.history.open), "the list closes");
    // Delete the one that was not open: it is gone from the list and from the disk.
    w.act(|p, _, cx| p.toggle_history(cx));
    w.until("the chats", |p| p.history_titles().is_some());
    w.act(|p, _, cx| p.delete(&first, cx));
    w.until("the list without it", |p| {
        p.history_titles().is_some_and(|t| t == ["A better name"])
    });
    assert!(assistant.chats(&graph).iter().all(|h| h.id != first));
}

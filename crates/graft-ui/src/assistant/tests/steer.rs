//! A message while an answer comes: Enter steers, Ctrl+Enter keeps it for after, and what waits can be changed.

use super::*;
use crate::popup;
use graft_assistant::chats::{Said, SaidState};

pub(super) fn waiting(w: &mut Window) -> Vec<String> {
    w.read(|p| {
        let chat = p.shown.as_ref().map(|s| &s.chat);
        let waiting = chat.into_iter().flat_map(|c| &c.waiting);
        waiting.map(|w| w.draft.text.clone()).collect()
    })
}

fn said(w: &mut Window) -> Vec<Said> {
    w.read(|p| {
        last(p)
            .map(|t| t.said().cloned().collect())
            .unwrap_or_default()
    })
}

fn read(w: &mut Window) {
    w.until("it is read", |p| {
        last(p).is_some_and(|t| t.said().count() > 0 && t.said().all(Said::is_read))
    });
}

fn writes(w: &mut Window) {
    w.until("text", |p| last(p).is_some_and(|t| text(t).contains("two")));
}

fn answers() -> Vec<Script> {
    vec![
        script("wide", vec![Step::say("Wide it is.")]),
        script("after", vec![Step::say("And after.")]),
        script("", vec![slow(Step::say(LONG)), Step::say("Wide it is.")]),
    ]
}

/// A turn that asks before it runs.
fn asks() -> Vec<Script> {
    let node = json!({"op": "add_node", "id": "send", "type": "HttpRequest", "inputs": {
        "url": {"value": "http://127.0.0.1:9"}, "body": {"value": "none"}, "method": {"value": "GET"}}});
    let steps = vec![
        Step::call("edit_graph", json!({"ops": [node]})),
        Step::call("run", json!({})),
        Step::say("To the other one then."),
    ];
    vec![script("", steps)]
}

fn question(w: &mut Window) {
    w.until("a question", |p| p.asking().is_some());
}

#[gpui_kit::test]
fn enter_steers_the_answer_that_comes(cx: &mut TestAppContext) {
    let mut w = Window::open("steer", answers(), cx);
    w.ask("count");
    writes(&mut w);
    assert!(
        w.cx.debug_bounds("assistant-steer").is_none(),
        "nothing to send yet"
    );
    w.write("wide");
    assert!(w.cx.debug_bounds("assistant-steer").is_some());
    w.keys("enter");
    assert_eq!(w.in_the_box(), "");
    assert!(w.kinds().contains(&Kind::Message), "it shows at once");
    assert!(w.in_box());
    read(&mut w);
    w.ended();
    let turns = w.read(|p| p.shown.as_ref().map(|s| s.chat.turns().count()));
    assert_eq!(turns, Some(1), "the same turn");
    assert!(text(&w.last()).ends_with("Wide it is."));
    let heard = w.read(|p| p.heard.join(". "));
    assert!(heard.contains("Your message was read"), "{heard}");
    let kinds = w.kinds();
    let at = |kind| kinds.iter().position(|k| *k == kind);
    assert!(at(Kind::Text) < at(Kind::Message), "{kinds:?}");
    assert_eq!(kinds.last(), Some(&Kind::Actions));
}

#[gpui_kit::test]
fn a_question_stays_and_the_message_waits_under_it_or_answers_it(cx: &mut TestAppContext) {
    let mut w = Window::open("steer-ask", asks(), cx);
    w.ask("send it");
    question(&mut w);
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.ask("first");
    assert_eq!(said(&mut w)[0].state, SaidState::Waiting);
    let kinds = w.kinds();
    assert_eq!(kinds[kinds.len() - 2..], [Kind::Question, Kind::Message]);
    // Up brings it back to be changed.
    w.keys("up");
    assert_eq!(w.in_the_box(), "first");
    assert!(said(&mut w).is_empty());
    // The small menu, with the keyboard: Tab goes to Steer and to its arrow.
    let more = w.cx.debug_bounds("assistant-steer-more").expect("the menu");
    w.cx.simulate_click(more.center(), gpui_kit::Modifiers::default());
    w.cx.run_until_parked();
    let pressed =
        w.cx.update(|window, cx| popup::press("Answer the Question With This", window, cx));
    assert!(pressed);
    w.cx.run_until_parked();
    w.ended();
    assert_eq!(said(&mut w)[0].draft.text, "first");
    let run = w.last().parts.iter().find_map(|p| match p {
        Part::Tool(t) if t.name == "run" => Some(t.result.clone()),
        _ => None,
    });
    assert!(run.is_some_and(|r| r.contains("first")));
    assert!(w.kinds().contains(&Kind::Answered));
}

#[gpui_kit::test]
fn stop_puts_everything_unread_back_into_the_box(cx: &mut TestAppContext) {
    let mut w = Window::open("steer-stop", asks(), cx);
    w.ask("send it");
    question(&mut w);
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.ask("wide");
    w.write("after");
    w.keys("ctrl-enter");
    w.write("half a");
    w.keys("escape");
    w.ended();
    assert_eq!(w.in_the_box(), "wide\n\nafter\n\nhalf a");
    assert!(waiting(&mut w).is_empty() && said(&mut w).is_empty());
    assert_eq!(w.last().end, Some(End::Stopped));
}

#[gpui_kit::test]
fn what_waits_is_moved_removed_and_sent_now(cx: &mut TestAppContext) {
    let mut w = Window::open("steer-list", answers(), cx);
    w.ask("count");
    writes(&mut w);
    for text in ["after one", "after two", "wide"] {
        w.write(text);
        w.keys("ctrl-enter");
    }
    assert!(w.cx.debug_bounds("assistant-waiting").is_some());
    let ids = w.read(|p| {
        let chat = &p.shown.as_ref().expect("a chat").chat;
        let ids = chat.waiting.iter().map(|w| w.id.clone());
        ids.collect::<Vec<_>>()
    });
    w.act(|p, _, cx| p.move_waiting(&ids[1], true, cx));
    assert_eq!(waiting(&mut w), ["after two", "after one", "wide"]);
    w.act(|p, window, cx| p.drop_message(&ids[0], window, cx));
    w.act(|p, _, cx| p.send_now(&ids[2], cx));
    assert_eq!(waiting(&mut w), ["after two"]);
    w.until("both turns", |p| {
        let turns = p.shown.as_ref().map(|s| s.chat.turns().count());
        turns == Some(2) && !p.running()
    });
    let first = w.read(|p| {
        let turn = p
            .shown
            .as_ref()
            .and_then(|s| s.chat.turns().next().cloned());
        turn.expect("a turn")
    });
    assert_eq!(first.said().next().map(|s| &*s.draft.text), Some("wide"));
    assert_eq!(w.last().draft.text, "after two");
}

/// The chat is left with a message on its way: it is there when the chat comes back.
#[gpui_kit::test]
fn another_chat_in_between_keeps_what_waits(cx: &mut TestAppContext) {
    let mut w = Window::open("steer-away", asks(), cx);
    w.ask("send it");
    question(&mut w);
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.ask("wide");
    let id = w
        .read(|p| p.talk.as_ref().map(|t| t.chat_id()))
        .expect("a chat");
    w.act(|p, window, cx| p.new_chat(window, cx));
    assert!(said(&mut w).is_empty());
    w.act(|p, _, cx| p.open_chat(&id, cx));
    w.until("the first chat", |p| {
        last(p).is_some_and(|t| t.said().count() == 1)
    });
}

/// A run goes on while the message is read: its card follows it, and its Stop ends only the run.
#[gpui_kit::test]
fn the_card_of_a_run_stays_with_it_after_a_message(cx: &mut TestAppContext) {
    let server = std::net::TcpListener::bind("127.0.0.1:0").expect("a server");
    let url = format!("http://{}", server.local_addr().expect("an address"));
    let node = json!({"op": "add_node", "id": "send", "type": "HttpRequest", "inputs": {
        "url": {"value": url}, "body": {"value": "none"}, "method": {"value": "GET"}}});
    let steps = vec![
        Step::call("edit_graph", json!({"ops": [node]})),
        Step::call("run", json!({})),
        Step::say("It still runs."),
    ];
    let mut w = Window::open("steer-run", vec![script("", steps)], cx);
    w.ask("send it");
    question(&mut w);
    w.act(|p, _, cx| {
        let id = p.asking().expect("a question");
        p.answer(&id, true, false, "You allowed it", cx);
    });
    let _open = server.accept().expect("the run sends");
    w.act(|p, window, cx| p.focus_box(window, cx));
    w.ask("how long?");
    w.ended();
    assert_eq!(text(&w.last()), "It still runs.");
    let run = w.last().parts.iter().find_map(|p| match p {
        Part::Tool(t) if t.name == "run" => Some(t.clone()),
        _ => None,
    });
    let run = run.expect("the run");
    assert!(super::super::lines::went_on(&run), "{}", run.result);
    assert!(w.panel.read_with(w.cx, |p, cx| p.follows_a_run(cx)));
    let goes = w.panel.read_with(w.cx, |p, cx| p.goes_on_alone(&run, cx));
    assert!(goes, "its card shows how far it is");
    w.read(|p| p.talk.clone())
        .expect("a chat")
        .stop_runs(run.jobs);
}

/// Several runs nobody waits for: one card says how many are done, shows what each made with its values, and its Stop ends
/// them all, while the answer's Stop leaves them.
#[gpui_kit::test]
fn runs_that_go_on_by_themselves_have_one_card(cx: &mut TestAppContext) {
    use graft_core::{JobId, JobStatus, QueueAction, graph::Origin};
    let words = json!([
        {"op": "add_node", "id": "words", "type": "StringConcat", "inputs": {"parts.0": {"value": "fox"}, "parts.1": {"value": "!"}}},
        {"op": "add_node", "id": "see", "type": "PreviewText", "inputs": {"text": {"from": "words:text"}}}]);
    let sets =
        json!([{"words:parts.0": "one"}, {"words:parts.0": "two"}, {"words:parts.0": "three"}]);
    let start = vec![
        Step::call("edit_graph", json!({"ops": words})),
        Step::call("run", json!({"sets": sets, "wait": false})),
        Step::say("They go on."),
    ];
    let scripts = vec![
        script("start", start),
        script("talk", vec![Step::say("Of course.")]),
        script(
            "again",
            vec![
                Step::call("queue", json!({"action": "retry"})),
                Step::say("Started."),
            ],
        ),
    ];
    let mut w = Window::open("alone", scripts, cx);
    let engine = w
        .panel
        .read_with(w.cx, |p, cx| p.bridge.read(cx).engine().cloned());
    let engine = engine.expect("an engine");
    let handle = engine.handle().clone();
    let queue = |action| {
        handle
            .block_on(engine.queue(action, Origin::Ui))
            .expect("the queue")
    };
    queue(QueueAction::Pause);
    w.ask("start");
    w.ended();
    let run = w.last().parts.iter().find_map(|p| match p {
        Part::Tool(t) if t.name == "run" => Some(t.clone()),
        _ => None,
    });
    let run = run.expect("the run");
    assert_eq!(run.jobs.len(), 3);
    // They only show texts: the card promises no picture.
    assert!(w.cx.debug_bounds("run-live").is_some(), "the card is shown");
    assert!(w.cx.debug_bounds("picture-to-come").is_none());
    // The chat goes on while they wait, and the card still follows them.
    for _ in 0..3 {
        w.ask("talk");
        w.ended();
    }
    let alone = |w: &mut Window| {
        w.panel
            .read_with(w.cx, |p, cx| (p.goes_on_alone(&run, cx), p.leaves_runs(cx)))
    };
    assert_eq!(alone(&mut w), (true, true));
    let status = |job: &String| {
        engine
            .job_snapshot(&JobId(job.clone()))
            .expect("a run")
            .status
    };
    assert!(run.jobs.iter().all(|j| status(j) == JobStatus::Queued));
    w.read(|p| p.talk.clone())
        .expect("a chat")
        .stop_runs(run.jobs.clone());
    w.until("all stopped", |_| {
        run.jobs.iter().all(|j| status(j) == JobStatus::Cancelled)
    });
    // Its card says so once the window has heard of each, and still does after a restart.
    let stopped = |ends: crate::runs::Tally| (ends.ok, ends.failed, ends.cancelled);
    let since = Instant::now();
    loop {
        w.until("what there is to hear", |_| true);
        w.cx.run_until_parked();
        let ends = w.panel.read_with(w.cx, |p, cx| p.ends_of(&run, cx));
        if stopped(ends) == (0, 0, 3) {
            break;
        }
        assert!(since.elapsed().as_secs() < 20, "the card says {ends:?}");
        std::thread::sleep(Duration::from_millis(4));
    }
    w.shell
        .clone()
        .update_in(w.cx, |s, _, cx| s.write_history(cx));
    let next = crate::queue::History::load(Some(&w.dir.0));
    assert_eq!(stopped(next.ends_of(&run.jobs)), (0, 0, 3));
    // What was stopped is made again: another card, with the values of each.
    w.ask("again");
    w.ended();
    let again = w.last().parts.iter().find_map(|p| match p {
        Part::Tool(t) if t.name == "queue" => Some(t.clone()),
        _ => None,
    });
    let again = again.expect("the retry");
    assert_eq!(again.jobs.len(), 3);
    let given = w.panel.read_with(w.cx, |p, cx| p.given_to(&again, 1, cx));
    assert!(given.is_some_and(|g| g.contains("two")));
    queue(QueueAction::Resume);
    w.until("all done", |_| {
        again.jobs.iter().all(|j| status(j) == JobStatus::Succeeded)
    });
}

/// What the empty box says is never cut: a shorter sentence takes its place.
#[gpui_kit::test]
fn the_hint_in_the_box_fits_it(cx: &mut TestAppContext) {
    let mut w = Window::open("hint", vec![], cx);
    let says = |w: &mut Window| {
        w.cx.run_until_parked();
        w.act(|_, _, cx| cx.notify());
        w.cx.run_until_parked();
        w.read(|p| p.composer.says())
    };
    assert_eq!(says(&mut w), "Ask for a change or something new");
    w.act(|p, _, _| p.composer.set_boxed(px(200.0)));
    let hint = w.panel.clone().update_in(w.cx, |p, window, _| {
        (p.hint(false, window), p.hint(true, window))
    });
    assert_eq!(hint, ("Ask for a change", "Add something"));
}

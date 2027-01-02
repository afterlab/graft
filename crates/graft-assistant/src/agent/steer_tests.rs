//! A message while a turn goes on, with the model on this PC played back: the loop, the tools and the questions are real.

use super::tests::*;
use super::*;
use crate::{
    chats::{Chats, Draft, End, Part, SaidState, ToolState, Waiting},
    fake::{Fails, Step},
};
use graft_core::{JobStatus, graph::TurnEdits};
use serde_json::{Value, json};

fn add(id: &str) -> Step {
    Step::call(
        "edit_graph",
        json!({"ops": [{"op": "add_node", "id": id, "type": "String"}]}),
    )
}

fn slow(step: Step) -> Step {
    Step {
        word_ms: 30,
        ..step
    }
}

fn long() -> Step {
    slow(Step::say(&"word ".repeat(400)))
}

/// What the user said into the newest turn: the words, and whether they are read.
fn said(s: &Snapshot) -> Vec<(&str, SaidState)> {
    let said = last(s).said();
    said.map(|s| (s.draft.text.as_str(), s.state)).collect()
}

fn waiting(s: &Snapshot) -> Vec<&str> {
    let waiting = s.chat.waiting.iter();
    waiting.map(|w| w.draft.text.as_str()).collect()
}

/// The messages of the step with this number: who, and the first line.
fn read(app: &App, step: usize) -> Vec<(String, String)> {
    let asked = app.fake.asked();
    let messages = asked[step].params["messages"].as_array().unwrap().clone();
    let of = |v: &Value| v.as_str().unwrap_or_default().to_owned();
    let line = |v: &Value| of(v).lines().next().unwrap_or_default().trim().to_owned();
    messages
        .iter()
        .skip(1)
        .map(|m| (of(&m["role"]), line(&m["text"])))
        .collect()
}

async fn writing(talk: &Talk) {
    until(talk, "some words", |s| text(s).contains("word word ")).await;
}

async fn question(talk: &Talk) -> graft_core::ApprovalRequest {
    let s = until(talk, "a question", |s| {
        matches!(s.state, State::Question(_))
    })
    .await;
    match s.state {
        State::Question(q) => *q,
        _ => unreachable!(),
    }
}

async fn silent() -> (tokio::net::TcpListener, String) {
    let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    (server, url)
}

fn request(url: &str) -> Step {
    let inputs =
        json!({"url": {"value": url}, "body": {"value": "none"}, "method": {"value": "GET"}});
    Step::call(
        "edit_graph",
        json!({"ops": [{"op": "add_node", "id": "send", "type": "HttpRequest", "inputs": inputs}]}),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn a_long_text_ends_where_it_is_and_the_turn_goes_on_with_the_message() {
    let steps = vec![add("one"), long(), add("two"), Step::say("Both are there.")];
    let app = app("steer-text", steps).await;
    let talk = app.talk();
    talk.send("Make one".into());
    writing(&talk).await;
    talk.steer("And two".into());
    let s = ended(&talk).await;
    assert_eq!(s.chat.turns().count(), 1, "the same turn");
    assert_eq!(last(&s).end, Some(End::Answered));
    assert_eq!(said(&s), [("And two", SaidState::Read)]);
    // In the order it happened, and what it had written stays.
    let kinds: Vec<&str> = last(&s)
        .parts
        .iter()
        .map(|p| match p {
            Part::Thinking { .. } => "thought",
            Part::Text { .. } => "text",
            Part::Tool(_) => "tool",
            Part::Said(_) => "said",
        })
        .collect();
    assert_eq!(kinds, ["tool", "text", "said", "tool", "text"]);
    assert!(text(&s).split_whitespace().count() < 300);
    let read = read(&app, 2);
    let who: Vec<&str> = read.iter().map(|(who, _)| who.as_str()).collect();
    assert_eq!(who, ["user", "assistant", "tool", "assistant", "user"]);
    assert_eq!(read[4].1, "And two");
    // The workflow stands with the newest message, as it is by then, and only there.
    let messages = app.fake.asked()[2].params["messages"].clone();
    assert!(!messages[1]["text"].as_str().unwrap().contains("<workflow>"));
    let newest = messages[5]["text"].as_str().unwrap();
    assert!(
        newest.contains("<workflow>") && newest.contains("1 node"),
        "{newest}"
    );
    // One Undo takes back what came before the message and after it.
    let id = last(&s).id.clone();
    assert_eq!((last(&s).changes, talk.edits(&id)), (2, TurnEdits::Newest));
    talk.undo(&id);
    let (_, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    assert!(graph.nodes.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn several_in_a_row_are_read_in_order_and_one_can_be_taken_back_before() {
    let (_server, url) = silent().await;
    let steps = vec![
        request(&url),
        Step::call("run", json!({})),
        Step::say("Good."),
    ];
    let app = app("steer-row", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let q = question(&talk).await;
    for text in ["first", "never", "second", "third"] {
        talk.steer(text.into());
    }
    // The question stays, and they wait for it.
    let s = talk.snapshot();
    assert!(matches!(s.state, State::Question(_)));
    assert!(
        said(&s)
            .iter()
            .all(|(_, state)| *state == SaidState::Waiting)
    );
    let id = last(&s).said().nth(1).unwrap().id.clone();
    assert_eq!(talk.take(&id), Some(Draft::from("never")));
    assert_eq!(talk.take(&id), None, "once");
    talk.answer(&q.id, false, false);
    let s = ended(&talk).await;
    let all = ["first", "second", "third"].map(|t| (t, SaidState::Read));
    assert_eq!(said(&s), all);
    let read = read(&app, 2);
    let newest: Vec<&str> = read[read.len() - 3..].iter().map(|(_, t)| &**t).collect();
    assert_eq!(newest, ["first", "second", "third"]);
    assert_eq!(app.fake.asked().len(), 3, "all in one step");
    let first = last(&s).said().next().unwrap().id.clone();
    assert_eq!(talk.take(&first), None, "what is read cannot be taken back");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_answers_the_question_when_the_user_wants_that() {
    let (_server, url) = silent().await;
    let steps = vec![
        request(&url),
        Step::call("run", json!({})),
        Step::say("To the other one then."),
    ];
    let app = app("steer-answer", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let q = question(&talk).await;
    talk.answer_with(&q.id, "to the other address".into());
    let s = ended(&talk).await;
    let run = tools(&s)[1];
    assert_eq!(run.state, ToolState::Failed);
    assert!(
        run.result.contains("to the other address"),
        "{}",
        run.result
    );
    assert_eq!(said(&s), [("to the other address", SaidState::Read)]);
    assert!(app.engine.pending_approvals().is_empty());
    assert_eq!(text(&s), "To the other one then.");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_goes_on_while_the_message_is_read() {
    let (server, url) = silent().await;
    let steps = vec![
        request(&url),
        Step::call("run", json!({})),
        Step::say("It still runs."),
    ];
    let app = app("steer-run", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let q = question(&talk).await;
    talk.answer(&q.id, true, false);
    let mut open = server.accept().await.unwrap();
    talk.steer("How long will it take?".into());
    let s = ended(&talk).await;
    let run = tools(&s)[1];
    assert_eq!(run.state, ToolState::Done);
    assert!(run.result.starts_with(crate::GOES_ON), "{}", run.result);
    assert_eq!(run.jobs.len(), 1);
    assert_eq!(text(&s), "It still runs.");
    let jobs = app.engine.runtime().jobs();
    assert_eq!(jobs[0].status, JobStatus::Running, "nobody stopped it");
    talk.stop_runs(run.jobs.clone());
    // A request that is out cannot be called back: "try later" makes the node look.
    let later = b"HTTP/1.1 429 Too Many Requests\r\nretry-after: 1\r\ncontent-length: 0\r\n\r\n";
    tokio::io::AsyncWriteExt::write_all(&mut open.0, later)
        .await
        .unwrap();
    let began = std::time::Instant::now();
    while app.engine.runtime().jobs()[0].status == JobStatus::Running {
        assert!(began.elapsed().as_secs() < 15);
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn calls_that_were_still_to_come_are_left_out_and_said_so() {
    let (_server, url) = silent().await;
    let call = |name: &str, arguments: Value| crate::fake::Call {
        name: name.into(),
        arguments,
    };
    let op = json!({"ops": [{"op": "add_node", "id": "late", "type": "String"}]});
    let both = Step {
        calls: vec![call("run", json!({})), call("edit_graph", op)],
        ..Step::default()
    };
    let app = app("steer-rest", vec![request(&url), both, Step::say("Fine.")]).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let q = question(&talk).await;
    talk.steer("no more nodes".into());
    talk.answer(&q.id, false, false);
    let s = ended(&talk).await;
    let left = tools(&s)[2];
    assert_eq!(left.state, ToolState::Stopped);
    assert!(
        left.result.contains("the user wrote something"),
        "{}",
        left.result
    );
    let (_, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    assert!(graph.nodes.keys().all(|n| n.to_string() != "late"));
    assert_eq!(last(&s).end, Some(End::Answered));
}

/// Whatever the moment: read in the turn, or the next message. Never lost, never twice.
#[tokio::test(flavor = "multi_thread")]
async fn a_message_at_the_very_end_is_never_lost_and_never_sent_twice() {
    let steps = (0..400).map(|_| Step::say("a b c")).collect();
    let app = app("steer-end", steps).await;
    let (mut inside, mut next) = (0, 0);
    for n in 0..60_u64 {
        let talk = app.assistant().new_chat(&app.doc).unwrap();
        talk.send("go".into());
        tokio::time::sleep(Duration::from_micros(n * 60)).await;
        talk.steer("late".into());
        let done = |s: &Snapshot| {
            let late = s.chat.turns().any(|t| t.draft.text == "late")
                || s.chat.turns().any(|t| t.said().any(|s| s.is_read()));
            s.state == State::Idle && late
        };
        let s = until(&talk, "the message", done).await;
        let read = s.chat.turns().flat_map(|t| t.said()).count();
        let sent = s.chat.turns().filter(|t| t.draft.text == "late").count();
        assert_eq!(read + sent, 1, "{:?}", s.chat);
        assert!(s.chat.waiting.is_empty());
        assert!(s.chat.turns().all(|t| t.end == Some(End::Answered)));
        inside += read;
        next += sent;
    }
    assert_eq!(inside + next, 60);
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_gives_back_what_was_not_read_and_what_waited() {
    let (_server, url) = silent().await;
    let steps = vec![
        request(&url),
        Step::call("run", json!({})),
        Step::say("Gone on."),
        Step::say("And after."),
    ];
    let app = app("steer-stop", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    question(&talk).await;
    talk.send("after it".into());
    talk.steer("one".into());
    talk.steer("two".into());
    talk.stop();
    let s = ended(&talk).await;
    assert_eq!(last(&s).end, Some(End::Stopped));
    assert!(said(&s).is_empty());
    assert_eq!(waiting(&s), ["one", "two", "after it"]);
    // "Continue" takes those along that were meant for the turn.
    talk.go_on();
    let s = until(&talk, "both", |s| {
        s.state == State::Idle && s.chat.turns().count() == 2
    })
    .await;
    let first = s.chat.turns().next().unwrap();
    let read: Vec<&str> = first.said().map(|s| s.draft.text.as_str()).collect();
    assert_eq!(read, ["one", "two"]);
    assert_eq!(last(&s).draft.text, "after it");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failure_keeps_what_was_not_read() {
    let broken = Step {
        fails: Some(Fails::Crash),
        load: 20,
        ..slow(Step::default())
    };
    let app = app("steer-fail", vec![broken, Step::say("Now.")]).await;
    let talk = app.talk();
    talk.send("Go".into());
    // A load is not begun anew for it.
    until(&talk, "a load", |s| {
        matches!(s.state, State::Loading { of: 20, .. })
    })
    .await;
    talk.steer("wide".into());
    let s = ended(&talk).await;
    assert!(matches!(last(&s).end, Some(End::Failed(_))));
    assert_eq!((waiting(&s), app.fake.asked().len()), (vec!["wide"], 1));
    talk.go_on();
    let s = ended(&talk).await;
    assert_eq!(said(&s), [("wide", SaidState::Read)]);
    assert_eq!(text(&s), "Now.");
}

#[tokio::test(flavor = "multi_thread")]
async fn messages_that_wait_are_moved_removed_and_sent_now() {
    let app = app("steer-list", vec![long(), Step::say("Done.")]).await;
    let talk = app.talk();
    talk.send("Go".into());
    writing(&talk).await;
    for text in ["a", "b", "c", "d"] {
        talk.send(text.into());
    }
    let id = |text: &str| {
        let s = talk.snapshot();
        let of = |w: &&Waiting| w.draft.text == text;
        s.chat.waiting.iter().find(of).unwrap().id.clone()
    };
    talk.move_waiting(&id("c"), true);
    talk.move_waiting(&id("a"), false);
    talk.move_waiting(&id("c"), true);
    talk.move_waiting(&id("d"), false);
    assert_eq!(waiting(&talk.snapshot()), ["c", "a", "b", "d"]);
    assert_eq!(talk.take(&id("a")), Some(Draft::from("a")));
    talk.send_now(&id("b"));
    let s = until(&talk, "all", |s| {
        s.state == State::Idle && s.chat.turns().count() == 3
    })
    .await;
    let first = s.chat.turns().next().unwrap();
    assert_eq!(
        first.said().map(|s| &*s.draft.text).collect::<Vec<_>>(),
        ["b"]
    );
    let sent: Vec<&str> = s.chat.turns().map(|t| t.draft.text.as_str()).collect();
    assert_eq!(sent, ["Go", "c", "d"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn files_and_named_nodes_come_along_with_the_message() {
    let app = app("steer-files", vec![add("sky"), long(), Step::say("Seen.")]).await;
    let talk = app.talk();
    let file = |name: &str| {
        let path = app.folder().join(name);
        std::fs::write(&path, format!("text of {name}")).unwrap();
        crate::chats::TextFile::read(&path, 100).unwrap().unwrap()
    };
    talk.send(Draft {
        text: "Make a sky".into(),
        files: vec![file("one.txt")],
        ..Draft::default()
    });
    writing(&talk).await;
    talk.steer(Draft {
        text: "like this".into(),
        files: vec![file("two.txt")],
        nodes: vec!["sky".into()],
        ..Draft::default()
    });
    ended(&talk).await;
    let asked = app.fake.asked();
    let messages = asked[2].params["messages"].as_array().unwrap().clone();
    let newest = messages.last().unwrap()["text"].as_str().unwrap();
    for part in ["text of two.txt", "attachment:2 (text)", "sky"] {
        assert!(newest.contains(part), "{part}: {newest}");
    }
    assert!(!newest.contains("attachment:1"), "{newest}");
}

/// The app is closed, or ends, with messages on their way: they are there again, and nothing is sent by itself.
#[tokio::test(flavor = "multi_thread")]
async fn a_closed_app_brings_them_back_and_an_older_one_reads_the_chat() {
    let app = app("steer-close", vec![long(), Step::say("New.")]).await;
    let talk = app.talk();
    talk.send("Go".into());
    writing(&talk).await;
    talk.send("after it".into());
    let chats = Chats::new(&app.folder().join("data"));
    let id = talk.chat_id();
    let began = std::time::Instant::now();
    let file = loop {
        match chats.load(&id) {
            Ok(chat) if !chat.waiting.is_empty() => break chat,
            _ => assert!(began.elapsed().as_secs() < 10, "it is never written"),
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(file.waiting[0].draft.text, "after it");
    assert_eq!(file.head.version, 1, "an older Graft reads this");
    talk.stop();
    ended(&talk).await;

    // As it was on disk when a message was not read yet.
    let mut chat = chats.load(&id).unwrap();
    for entry in &mut chat.entries {
        if let crate::chats::Entry::Turn(t) = entry {
            let t = Arc::make_mut(t);
            t.end = None;
            t.parts
                .push(Part::Said(crate::chats::Said::new("wide".into())));
        }
    }
    chats.save(&mut chat).unwrap();
    let chat = chats.load(&id).unwrap();
    assert_eq!(chat.turns().next().unwrap().end, Some(End::Stopped));
    let back: Vec<(&str, bool)> = chat
        .waiting
        .iter()
        .map(|w| (w.draft.text.as_str(), w.steer))
        .collect();
    assert_eq!(back, [("wide", true), ("after it", false)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn another_chat_in_between_changes_nothing() {
    let (_server, url) = silent().await;
    let steps = vec![
        request(&url),
        Step::call("run", json!({})),
        Step::say("Read."),
    ];
    let app = app("steer-switch", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let q = question(&talk).await;
    talk.steer("wide".into());
    let other = app.assistant().new_chat(&app.doc).unwrap();
    assert!(other.snapshot().chat.waiting.is_empty());
    let back = app
        .assistant()
        .open_chat(&app.doc, &talk.chat_id())
        .unwrap();
    assert_eq!(said(&back.snapshot()), [("wide", SaidState::Waiting)]);
    back.answer(&q.id, false, false);
    let s = ended(&back).await;
    assert_eq!(said(&s), [("wide", SaidState::Read)]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_gives_a_turn_at_its_limit_new_room() {
    let limits = Limits {
        model_time: Duration::from_millis(3000),
        ..Limits::default()
    };
    let app = app_within("steer-limit", vec![long(), long()], limits).await;
    let talk = app.talk();
    talk.send("Go".into());
    writing(&talk).await;
    tokio::time::sleep(Duration::from_millis(1800)).await;
    talk.steer("on".into());
    tokio::time::sleep(Duration::from_millis(1900)).await;
    assert!(talk.is_running(), "its time counts from the message");
    assert_eq!(last(&ended(&talk).await).end, Some(End::Limit));
}

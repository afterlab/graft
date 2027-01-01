//! Runs as the Assistant starts, follows and steers them.

use crate::agent::tests::{App, app, ask, ended, text, tools, until};
use crate::{
    Assistant, GOES_ON, Snapshot, State,
    chats::{End, ToolState, ToolUse},
    fake::{Fake, Step},
};
use graft_core::{
    ApprovalKind, EngineApi as _, GraphSource, JobId, JobStatus, QueueAction, RunRequest,
    RunsQuestion, graph::Origin,
};
use serde_json::{Value, json};

fn words(text: &str) -> Step {
    let ops = json!([
        {"op": "add_node", "id": "words", "type": "StringConcat", "inputs": {"parts.0": {"value": text}, "parts.1": {"value": "!"}}},
        {"op": "add_node", "id": "see", "type": "PreviewText", "inputs": {"text": {"from": "words:text"}}},
    ]);
    Step::call("edit_graph", json!({"ops": ops}))
}

fn queue(action: &str) -> Step {
    Step::call("queue", json!({"action": action}))
}

async fn pause(app: &App, action: QueueAction) {
    app.engine.queue(action, Origin::Ui).await.unwrap();
}

/// Runs the user starts.
async fn theirs(app: &App, count: u32) -> Vec<JobId> {
    let source = GraphSource::Doc {
        doc: app.doc.clone(),
    };
    let run = json!({"source": source, "count": count, "origin": Origin::Ui});
    let run: RunRequest = serde_json::from_value(run).unwrap();
    app.engine.run(run).await.unwrap()
}

fn status(app: &App, job: &str) -> JobStatus {
    let snapshot = app.engine.job_snapshot(&JobId(job.into()));
    snapshot.unwrap().status
}

fn used(s: &Snapshot, i: usize) -> ToolUse {
    tools(s)[i].clone()
}

/// The same chat is asked again and again: each time the steps go on.
async fn turns(name: &str, steps: Vec<Vec<Step>>) -> App {
    let steps = steps.into_iter().enumerate().map(|(i, steps)| {
        let steps = steps.into_iter().chain([Step::say("Done.")]).collect();
        crate::fake::Script {
            when: Some(format!("turn {i}.")),
            steps,
        }
    });
    let mut app = app(name, Vec::new()).await;
    app.fake = Fake::new(steps.collect());
    let assistant = Assistant::scripted(app.engine.clone(), app.fake.clone());
    app.use_assistant(assistant);
    app
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_nobody_waits_for_goes_on_when_the_turn_ends_and_when_it_is_stopped() {
    let run = || Step::call("run", json!({"wait": false}));
    let slow = Step {
        word_ms: 40,
        ..Step::say(&"word ".repeat(400))
    };
    let app = turns(
        "alone",
        vec![
            vec![words("a fox"), run()],
            vec![run(), slow],
            vec![queue("wait")],
        ],
    )
    .await;
    pause(&app, QueueAction::Pause).await;
    let talk = app.talk();
    let s = ask(&talk, "turn 0.").await;
    let first = used(&s, 1);
    assert!(first.result.starts_with(GOES_ON), "{}", first.result);
    assert_eq!((first.state, first.jobs.len()), (ToolState::Done, 1));

    talk.send("turn 1.".into());
    let s = until(&talk, "writing", |s| s.state == State::Writing).await;
    let second = used(&s, 0).jobs[0].clone();
    talk.stop();
    let s = ended(&talk).await;
    assert_eq!(crate::agent::tests::last(&s).end, Some(End::Stopped));
    for job in [&first.jobs[0], &second] {
        assert_eq!(status(&app, job), JobStatus::Queued, "Stop ends the answer");
    }

    // It waits for both, whatever turn began them, and the second card is not one more.
    talk.send("turn 2.".into());
    until(&talk, "waiting", |s| s.state == State::Tool).await;
    pause(&app, QueueAction::Resume).await;
    let s = ended(&talk).await;
    let waited = used(&s, 0);
    assert!(waited.jobs.is_empty());
    assert_eq!(waited.result.matches("The run is done.").count(), 2);
    assert!(waited.result.contains("a fox!"), "{}", waited.result);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_wait_ends_for_the_user_and_when_the_queue_stands_still() {
    let app = turns(
        "waits",
        vec![
            vec![words("a fox"), Step::call("run", json!({}))],
            vec![queue("wait")],
        ],
    )
    .await;
    pause(&app, QueueAction::Pause).await;
    let talk = app.talk();
    let s = ask(&talk, "turn 0.").await;
    let ran = used(&s, 1);
    assert!(
        ran.result.starts_with(GOES_ON) && ran.result.contains("it is paused"),
        "{}",
        ran.result
    );
    assert_eq!(status(&app, &ran.jobs[0]), JobStatus::Queued);

    talk.send("turn 1.".into());
    until(&talk, "waiting", |s| s.state == State::Tool).await;
    talk.steer("and make it blue".into());
    let s = ended(&talk).await;
    let waited = used(&s, 0);
    assert!(
        waited.result.starts_with("Not done yet: the user wrote"),
        "{}",
        waited.result
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn runs_of_the_user_are_cancelled_and_overtaken_only_with_their_yes() {
    let app = turns(
        "theirs",
        vec![
            vec![words("a fox")],
            vec![queue("cancel")],
            vec![Step::call(
                "queue",
                json!({"action": "cancel", "state": "queued", "jobs": ["batch:first"]}),
            )],
            vec![Step::call("run", json!({"wait": false})), queue("first")],
        ],
    )
    .await;
    pause(&app, QueueAction::Pause).await;
    let talk = app.talk();
    ask(&talk, "turn 0.").await;
    let jobs = theirs(&app, 3).await;
    // Without names it is about what the chat began.
    let s = ask(&talk, "turn 1.").await;
    assert!(
        used(&s, 0)
            .result
            .starts_with("This chat has no run to cancel."),
        "{}",
        used(&s, 0).result
    );
    let s = ask(&talk, "turn 2.").await;
    let named = used(&s, 0);
    assert!(
        named.state == ToolState::Failed && named.result.contains("batch:first"),
        "{}",
        named.result
    );
    assert!(app.engine.pending_approvals().is_empty());

    talk.send("turn 3.".into());
    let s = until(&talk, "a question", |s| {
        matches!(s.state, State::Question(_))
    })
    .await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    let ApprovalKind::Runs { action, .. } = &q.kind else {
        panic!("{:?}", q.kind)
    };
    assert!(matches!(action, RunsQuestion::First), "{action:?}");
    talk.answer(&q.id, false, false);
    let s = ended(&talk).await;
    assert_ne!(used(&s, 1).state, ToolState::Done);
    for job in &jobs {
        assert_eq!(status(&app, &job.0), JobStatus::Queued);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_very_long_queue_is_told_in_a_few_lines() {
    let app = turns(
        "many",
        vec![
            vec![words("a fox")],
            vec![
                queue("list"),
                Step::call(
                    "queue",
                    json!({"action": "list", "state": "queued", "limit": 100}),
                ),
            ],
        ],
    )
    .await;
    pause(&app, QueueAction::Pause).await;
    let talk = app.talk();
    ask(&talk, "turn 0.").await;
    let jobs = theirs(&app, 1490).await;
    assert_eq!(jobs.len(), 1490);
    let s = ask(&talk, "turn 1.").await;
    for i in 0..2 {
        let said = used(&s, i).result;
        println!("{said}");
        assert!(said.len() <= 2_600, "{} bytes", said.len());
        assert!(
            said.starts_with("Nothing runs, 1490 waiting. The queue is paused"),
            "{said}"
        );
    }
    assert!(used(&s, 0).result.contains("0 of 1490 done"));
}

/// Values of one run, and what is not one: a seed stays, an answer names each.
#[tokio::test(flavor = "multi_thread")]
async fn runs_with_other_values_say_which_and_change_nothing() {
    let sets: Vec<Value> = ["one", "two", "three"]
        .iter()
        .map(|w| json!({"words:parts.0": w}))
        .collect();
    let wrong = json!({"sets": [{"nobody:value": 1}]});
    let app = turns(
        "sets",
        vec![vec![
            words("a fox"),
            Step::call("run", json!({"sets": sets})),
            Step::call("run", wrong),
        ]],
    )
    .await;
    let s = ask(&app.talk(), "turn 0.").await;
    assert_eq!(text(&s), "Done.");
    let many = used(&s, 1);
    assert_eq!(many.jobs.len(), 3);
    for word in ["one", "two", "three"] {
        let told = many.result.contains(&format!("words:parts.0=\"{word}\""));
        assert!(
            told && many.result.contains(&format!("{word}!")),
            "{}",
            many.result
        );
    }
    let wrong = used(&s, 2);
    assert_eq!(wrong.state, ToolState::Failed);
    assert!(wrong.result.contains("nobody"), "{}", wrong.result);
    let (_, graph) = app.engine.get_graph(app.doc.clone()).await.unwrap();
    let kept = json!(graph)["nodes"]["words"]["inputs"]["parts.0"]["value"].clone();
    assert_eq!(kept, "a fox");
}

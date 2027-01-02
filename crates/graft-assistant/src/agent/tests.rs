//! The loop around recorded answers: the engine, the tools, the workflows and the questions are the real ones.

use super::*;
use crate::{
    chats::{Chats, Draft, End, Entry, Help, Part, ToolState, ToolUse},
    fake::{Fails, Step},
};
use graft_core::{Config, DocSource, JobStatus, graph::TurnEdits};
use serde_json::{Value, json};
use std::{
    path::{Path, PathBuf},
    time::Instant,
};

pub(super) struct App {
    pub engine: Arc<LocalEngine>,
    pub fake: Fake,
    assistant: Assistant,
    pub doc: DocId,
    dir: PathBuf,
}

impl Drop for App {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn open(engine: &Arc<LocalEngine>, title: &str) -> DocId {
    let title = title.to_owned();
    engine
        .open_document(DocSource::New { title })
        .await
        .unwrap()
}

pub(super) async fn app_within(name: &str, steps: Vec<Step>, limits: Limits) -> App {
    app_of(name, steps, limits, |_| ()).await
}

/// With packs of its own: `packs` writes them into the folder `packs` of the app's.
pub(super) async fn with_packs(name: &str, steps: Vec<Step>, packs: impl FnOnce(&Path)) -> App {
    app_of(name, steps, Limits::default(), packs).await
}

async fn app_of(name: &str, steps: Vec<Step>, limits: Limits, packs: impl FnOnce(&Path)) -> App {
    let dir = std::env::temp_dir().join(format!("graft-loop-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    packs(&dir);
    let defaults = Config::defaults();
    let mut plugin_dirs = defaults.plugin_dirs.clone();
    if dir.join("packs").is_dir() {
        plugin_dirs.push(dir.join("packs"));
    }
    let config = Config {
        plugin_dirs,
        network_file: Some(dir.join("network.toml")),
        data_dir: dir.join("data"),
        outputs_dir: dir.join("outputs"),
        // Never the folder of whoever runs the tests.
        workflows_dir: Some(dir.join("workflows")),
        ..defaults
    };
    // Not headless: questions wait for an answer, as in the window.
    let engine = LocalEngine::start(config, false).unwrap();
    let fake = Fake::steps(steps);
    App {
        assistant: Assistant::scripted_within(engine.clone(), fake.clone(), limits),
        doc: open(&engine, name).await,
        engine,
        fake,
        dir,
    }
}

pub(super) async fn app(name: &str, steps: Vec<Step>) -> App {
    app_within(name, steps, Limits::default()).await
}

impl App {
    pub fn talk(&self) -> Talk {
        self.assistant.talk(&self.doc).unwrap()
    }

    /// With another one in its place.
    pub fn use_assistant(&mut self, assistant: Assistant) {
        self.assistant = assistant;
    }

    pub fn assistant(&self) -> &Assistant {
        &self.assistant
    }

    /// The app's own folder, with `data` in it.
    pub fn folder(&self) -> &Path {
        &self.dir
    }

    async fn nodes(&self, doc: &DocId) -> Vec<String> {
        let (_, graph) = self.engine.get_graph(doc.clone()).await.unwrap();
        graph.nodes.keys().map(ToString::to_string).collect()
    }
}

/// The chats of an assistant that is gone keep neither it nor the engine.
#[tokio::test(flavor = "multi_thread")]
async fn nothing_stays_of_an_assistant_that_is_gone() {
    let app = app("gone", Vec::new()).await;
    let before = Arc::strong_count(&app.engine);
    let other = Assistant::scripted(app.engine.clone(), app.fake.clone());
    let clone = other.clone();
    let talk = other.talk(&app.doc).unwrap();
    drop((other, talk));
    assert!(clone.talk(&app.doc).is_some(), "one handle is left");
    drop(clone);
    // Its own threads let go of the engine a moment later.
    let began = Instant::now();
    while Arc::strong_count(&app.engine) != before {
        assert!(
            began.elapsed().as_secs() < 20,
            "{} handles, {before} before it",
            Arc::strong_count(&app.engine)
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

/// Waits for a state; fails after 20 s.
pub(super) async fn until(
    talk: &Talk,
    what: &str,
    reached: impl Fn(&Snapshot) -> bool,
) -> Snapshot {
    let began = Instant::now();
    loop {
        let now = talk.snapshot();
        if reached(&now) {
            return now;
        }
        assert!(
            began.elapsed().as_secs() < 20,
            "{what}: still {:?}",
            now.state
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

pub(super) async fn ended(talk: &Talk) -> Snapshot {
    until(talk, "the end", |s| s.state == State::Idle).await
}

pub(super) async fn ask(talk: &Talk, text: &str) -> Snapshot {
    talk.send(text.into());
    ended(talk).await
}

pub(super) fn last(s: &Snapshot) -> &crate::chats::Turn {
    s.chat.turns().next_back().unwrap()
}

pub(super) fn tools(s: &Snapshot) -> Vec<&ToolUse> {
    let parts = last(s).parts.iter();
    parts
        .filter_map(|p| match p {
            Part::Tool(u) => Some(u),
            _ => None,
        })
        .collect()
}

pub(super) fn text(s: &Snapshot) -> String {
    let parts = last(s).parts.iter();
    parts
        .filter_map(|p| match p {
            Part::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

fn add(id: &str) -> Step {
    edit(
        json!([{"op": "add_node", "id": id, "type": "String", "inputs": {"value": {"value": id}}}]),
    )
}

fn edit(ops: Value) -> Step {
    Step::call("edit_graph", json!({"ops": ops}))
}

fn slow(step: Step) -> Step {
    Step {
        word_ms: 40,
        ..step
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_new_problem_reaches_the_model_and_the_turn_is_one_undo_step() {
    let preview = json!([{"op": "add_node", "id": "show", "type": "PreviewText"}]);
    let link = json!([{"op": "connect", "from": "words:value", "to": "show:text"}]);
    let steps = vec![
        add("words"),
        edit(preview),
        edit(link),
        Step::say("It shows your text."),
    ];
    let app = app("repair", steps).await;
    let talk = app.talk();
    let s = ask(&talk, "Show me a text").await;
    assert_eq!(last(&s).end, Some(End::Answered));
    let answers: Vec<&str> = tools(&s).iter().map(|u| u.result.as_str()).collect();
    assert!(answers[0].contains("no problems"), "{}", answers[0]);
    assert!(
        answers[1].contains("New problems:") && answers[1].contains("show:text"),
        "{}",
        answers[1]
    );
    assert!(!answers[2].contains("New problems"), "{}", answers[2]);
    // The model read it, word for word.
    let asked = app.fake.asked();
    let read = asked[2].params["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .clone();
    assert_eq!(
        (read["role"].as_str(), read["text"].as_str()),
        (Some("tool"), Some(answers[1]))
    );

    let id = last(&s).id.clone();
    assert_eq!((last(&s).changes, talk.edits(&id)), (3, TurnEdits::Newest));
    talk.undo(&id);
    assert_eq!(
        (app.nodes(&app.doc).await.len(), talk.edits(&id)),
        (0, TurnEdits::Undone)
    );
    talk.redo(&id);
    assert_eq!(app.nodes(&app.doc).await, ["show", "words"]);
    app.engine.with_session(&app.doc, |s| s.end_coalescing());
    let own =
        json!({"ops": [{"op": "set_node_title", "scope": "root", "id": "words", "title": "Mine"}]});
    let tx = serde_json::from_value(own).unwrap();
    let origin = graft_core::graph::Origin::Ui;
    app.engine
        .edit_graph(app.doc.clone(), tx, None, origin)
        .await
        .unwrap();
    assert_eq!(talk.edits(&id), TurnEdits::Older);
}

#[tokio::test(flavor = "multi_thread")]
async fn only_its_own_tools_run() {
    let save = Step::call("save_graph", json!({"path": "/tmp/x.graft"}));
    let op = edit(json!([{"op": "remove_subgraph", "id": "sg_a"}]));
    let app = app("ten", vec![save, op, Step::say("I cannot.")]).await;
    let s = ask(&app.talk(), "Save it").await;
    let tools = tools(&s);
    assert!(
        tools[0]
            .result
            .starts_with("there is no tool \"save_graph\"")
    );
    assert!(tools[1].result.contains("no op \"remove_subgraph\""));
    assert!(tools.iter().all(|u| u.state == ToolState::Failed));
    let params = &app.fake.asked()[0].params;
    assert_eq!(params["tools"].as_array().unwrap().len(), TOOLS.len());
    let first = params["messages"][1]["text"].as_str().unwrap();
    assert!(
        first.starts_with("Save it\n\n<workflow>\ntitle: \"ten\", 0 nodes"),
        "{first}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_same_refused_call_ends_the_turn_the_third_time() {
    let wrong = || Step::call("describe_node", json!({"type": "Nonsense"}));
    let app = app(
        "repeat",
        vec![wrong(), wrong(), wrong(), Step::say("never said")],
    )
    .await;
    let s = ask(&app.talk(), "Go").await;
    let Some(End::Repeated { message }) = &last(&s).end else {
        panic!("{:?}", last(&s).end);
    };
    assert!(
        message.contains("failed 3 times") && message.contains("Nonsense"),
        "{message}"
    );
    assert_eq!(app.fake.asked().len(), 3);
}

#[tokio::test(flavor = "multi_thread")]
async fn after_twenty_calls_it_asks_and_goes_on() {
    let mut steps: Vec<Step> = (0..21).map(|i| add(&format!("n{i:02}"))).collect();
    steps.push(Step::say("All there."));
    let app = app("limit", steps).await;
    let talk = app.talk();
    let s = ask(&talk, "Add 21 texts").await;
    assert_eq!((&last(&s).end, tools(&s).len()), (&Some(End::Limit), 20));
    talk.go_on();
    let s = ended(&talk).await;
    assert_eq!((&last(&s).end, tools(&s).len()), (&Some(End::Answered), 21));
    assert_eq!(s.chat.turns().count(), 1);
    talk.undo(&last(&s).id);
    assert!(
        app.nodes(&app.doc).await.is_empty(),
        "one undo step, also over Continue"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_models_time_is_limited_and_waiting_is_free() {
    let words = "one two three four five six seven eight nine ten";
    let step = Step {
        // Longer than the whole limit: it does not count.
        wait_ms: 600,
        ..slow(Step::say(words))
    };
    let limits = Limits {
        model_time: Duration::from_millis(220),
        ..Limits::default()
    };
    let rest = Step::say(words);
    let app = app_within("time", vec![step, rest], limits).await;
    let talk = app.talk();
    let s = ask(&talk, "Count").await;
    assert_eq!(last(&s).end, Some(End::Limit));
    let so_far = text(&s);
    assert!(
        so_far.starts_with("one ") && so_far.len() < words.len(),
        "{so_far}"
    );
    // Continue: from the word it was at, nothing twice.
    talk.go_on();
    let s = ended(&talk).await;
    assert_eq!(
        (text(&s).as_str(), &last(&s).end),
        (words, &Some(End::Answered))
    );
    let asked = app.fake.asked();
    assert_eq!(asked[1].so_far["answer"], so_far);
    let newest = asked[1].params["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()["role"]
        .clone();
    assert_eq!(newest, "user");
}

/// Reaches the state, stops, and expects the turn to be over within a second.
async fn stopped_in(
    app: &App,
    talk: &Talk,
    what: &str,
    reached: impl Fn(&Snapshot) -> bool,
) -> Snapshot {
    until(talk, what, reached).await;
    let began = Instant::now();
    talk.stop();
    let s = ended(talk).await;
    let took = began.elapsed();
    assert!(took < Duration::from_secs(1), "{what}: {took:?}");
    assert_eq!(last(&s).end, Some(End::Stopped), "{what}");
    assert!(app.engine.pending_approvals().is_empty(), "{what}");
    let open = |u: &&ToolUse| matches!(u.state, ToolState::Writing | ToolState::Running);
    assert!(!tools(&s).iter().any(open), "{what}");
    s
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_ends_every_state_of_the_model_within_a_second() {
    let long = "word ".repeat(400);
    let steps = || {
        let of = |step: Step| {
            slow(Step {
                text: long.clone(),
                ..step
            })
        };
        vec![
            (
                "waiting",
                Step {
                    wait_ms: 60_000,
                    ..of(Step::default())
                },
            ),
            (
                "loading",
                Step {
                    load: 900,
                    ..of(Step::default())
                },
            ),
            (
                "reading",
                Step {
                    read: 900,
                    ..of(Step::default())
                },
            ),
            (
                "thinking",
                Step {
                    thinking: long.clone(),
                    ..of(Step::default())
                },
            ),
            ("writing", of(Step::default())),
            (
                "deaf",
                Step {
                    deaf: true,
                    ..of(Step::default())
                },
            ),
        ]
    };
    let app = app("stop", steps().into_iter().map(|(_, s)| s).collect()).await;
    let talk = app.talk();
    for (what, _) in steps() {
        talk.send(what.into());
        let s = stopped_in(&app, &talk, what, |s| match what {
            "waiting" => s.state == State::WaitingForRun,
            "loading" => matches!(s.state, State::Loading { done: 2.., of: 900 }),
            "reading" => matches!(s.state, State::Reading { done: 2.., of: 900 }),
            "thinking" => s.state == State::Thinking,
            _ => s.state == State::Writing,
        })
        .await;
        assert_eq!(last(&s).draft.text, what);
    }
}

/// A web address that takes a connection and never answers.
async fn silent() -> (tokio::net::TcpListener, String) {
    let server = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", server.local_addr().unwrap());
    (server, url)
}

fn request(url: &str) -> Step {
    let inputs =
        json!({"url": {"value": url}, "body": {"value": "none"}, "method": {"value": "GET"}});
    edit(json!([{"op": "add_node", "id": "send", "type": "HttpRequest", "inputs": inputs}]))
}

#[tokio::test(flavor = "multi_thread")]
async fn stop_denies_a_question_and_cancels_a_run() {
    let (server, url) = silent().await;
    let run = || Step::call("run", json!({}));
    let app = app("stop-run", vec![request(&url), run(), run()]).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let question = |s: &Snapshot| matches!(s.state, State::Question(_));
    let s = stopped_in(&app, &talk, "question", question).await;
    assert_eq!(tools(&s)[1].state, ToolState::Stopped);

    talk.go_on();
    let s = until(&talk, "question", question).await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    let sends = graft_core::ApprovalKindTag::SideEffect;
    assert_eq!(q.kind.tag(), sends, "{q:?}");
    talk.answer(&q.id, true, false);
    let (mut connection, _) = server.accept().await.unwrap();
    stopped_in(&app, &talk, "run", |s| s.state == State::Tool).await;
    // A request that is out cannot be called back. "Try later" makes the node look: it would send again, had the cancel
    // not reached it.
    let later = b"HTTP/1.1 429 Too Many Requests\r\nretry-after: 1\r\ncontent-length: 0\r\n\r\n";
    tokio::io::AsyncWriteExt::write_all(&mut connection, later)
        .await
        .unwrap();
    let began = Instant::now();
    loop {
        let jobs = app.engine.runtime().jobs();
        assert!(!jobs.is_empty());
        if jobs.iter().all(|j| j.status == JobStatus::Cancelled) {
            break;
        }
        assert!(
            began.elapsed().as_secs() < 10,
            "{:?}",
            jobs.iter().map(|j| j.status).collect::<Vec<_>>()
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_names_its_job_while_it_goes() {
    let (server, url) = silent().await;
    let app = app("run-job", vec![request(&url), Step::call("run", json!({}))]).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let s = until(&talk, "question", |s| matches!(s.state, State::Question(_))).await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    talk.answer(&q.id, true, false);
    let _connection = server.accept().await.unwrap();
    // The request is out and the run waits for its answer: the line of the run already names the job, for its card.
    let s = until(&talk, "the run's job", |s| {
        tools(s)
            .get(1)
            .is_some_and(|t| t.state == ToolState::Running && !t.jobs.is_empty())
    })
    .await;
    let named = tools(&s)[1].jobs.clone();
    let jobs: Vec<String> = app
        .engine
        .runtime()
        .jobs()
        .into_iter()
        .map(|j| j.job.0)
        .collect();
    assert_eq!(named, jobs);
    assert!(tools(&s)[0].jobs.is_empty(), "the edit started no run");
    talk.stop();
    ended(&talk).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn a_denied_question_is_an_answer_for_the_model() {
    let (_server, url) = silent().await;
    let steps = vec![
        request(&url),
        Step::call("run", json!({})),
        Step::say("Then not."),
    ];
    let app = app("denied", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let s = until(&talk, "question", |s| matches!(s.state, State::Question(_))).await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    assert_eq!(app.assistant.at_work().unwrap().doc(), app.doc);
    // The time of a step is that of its work, not of the person who thinks about the question.
    let asked = Duration::from_millis(1500);
    tokio::time::sleep(asked).await;
    talk.answer(&q.id, false, false);
    let s = ended(&talk).await;
    assert_eq!(
        (last(&s).end.clone(), text(&s)),
        (Some(End::Answered), "Then not.".into())
    );
    let run = tools(&s)[1];
    assert!(run.seconds < asked.as_secs_f64(), "{}", run.seconds);
    assert!(
        run.state == ToolState::Failed && run.result.contains("not now"),
        "{}",
        run.result
    );
    assert!(
        run.seconds < 0.7,
        "{} s: the wait is not the run's",
        run.seconds
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_run_takes_the_card_and_the_answer_goes_on() {
    let step = Step {
        pause: Some((2, 150)),
        ..slow(Step::say("one two three four"))
    };
    let app = app("pause", vec![step]).await;
    let talk = app.talk();
    let events = talk.events();
    let s = ask(&talk, "Count").await;
    assert_eq!(text(&s), "one two three four");
    let mut states = Vec::new();
    while let Ok(event) = events.try_recv() {
        if let Event::State(state) = event {
            states.push(state);
        }
    }
    let at = |state: State| states.iter().position(|s| *s == state);
    let waited = at(State::WaitingForRun).expect("it waited");
    assert!(at(State::Writing).unwrap() < waited);
    assert!(states[waited..].contains(&State::Writing));
    assert_eq!(states.last(), Some(&State::Idle));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_chat_works_on_its_own_workflow_whatever_tab_is_active() {
    let first = Step {
        text: "word ".repeat(6),
        ..slow(add("mine"))
    };
    let app = app("tabs", vec![first, add("mine_too"), Step::say("Done.")]).await;
    let talk = app.talk();
    talk.send("Add two".into());
    let other = open(&app.engine, "other").await;
    assert_eq!(app.engine.active_document(), Some(other.clone()));
    ended(&talk).await;
    assert_eq!(app.nodes(&app.doc).await, ["mine", "mine_too"]);
    assert!(app.nodes(&other).await.is_empty());
    // The other tab has a chat of its own.
    let there = app.assistant.talk(&other).unwrap();
    assert!(there.snapshot().chat.entries.is_empty());
    assert_eq!(app.talk().snapshot().chat.turns().count(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn two_chats_take_turns() {
    let app = app(
        "queue",
        vec![slow(Step::say("one two three four")), Step::say("two")],
    )
    .await;
    let (first, other) = (app.talk(), open(&app.engine, "second").await);
    let second = app.assistant.talk(&other).unwrap();
    first.send("a".into());
    until(&first, "writing", |s| s.state == State::Writing).await;
    second.send("b".into());
    assert_eq!(second.snapshot().state, State::Queued);
    assert_eq!(app.assistant.at_work().unwrap().doc(), app.doc);
    ended(&second).await;
    assert_eq!(last(&first.snapshot()).end, Some(End::Answered));
    // Stop in the line does not touch the one in front.
    first.send("c".into());
    until(&first, "work", |s| s.state != State::Queued).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn the_chat_goes_with_a_template_it_opens() {
    let steps = vec![
        Step::call("open_template", json!({"name": "words nobody uses"})),
        Step::call("open_template", json!({"name": "sdxl-text-to-image"})),
        add("extra"),
        Step::say("Here it is."),
    ];
    let app = app("template", steps).await;
    let talk = app.talk();
    let events = talk.events();
    let s = ask(&talk, "Make a picture").await;
    let opened = tools(&s)[1];
    assert_eq!(opened.state, ToolState::Done, "{}", opened.result);
    assert!(opened.result.contains(": Sampler"), "{}", opened.result);
    assert_ne!(s.doc, app.doc);
    assert!(app.nodes(&s.doc).await.contains(&"extra".to_owned()));
    assert!(app.nodes(&app.doc).await.is_empty());
    let moved =
        std::iter::from_fn(|| events.try_recv().ok()).any(|e| e == Event::Moved(s.doc.clone()));
    assert!(moved);
    // It is the new workflow's chat now; the old tab starts empty.
    let graph = app.engine.get_graph(s.doc.clone()).await.unwrap().1;
    assert_eq!(app.assistant.chats(&graph.id)[0].graph, graph.id);
    assert_eq!(
        app.assistant.talk(&s.doc).unwrap().chat_id(),
        talk.chat_id()
    );
    assert!(app.talk().snapshot().chat.entries.is_empty());
    talk.undo(&last(&s).id);
    assert!(!app.nodes(&s.doc).await.contains(&"extra".to_owned()));
}

/// Words find the user's own templates too: the answer says whose they are and nothing of where they lie.
#[tokio::test(flavor = "multi_thread")]
async fn words_find_a_template_of_the_users_own() {
    use graft_core::{templates::own, trash_bin::Bin};
    let steps = vec![
        Step::call("open_template", json!({"name": "winter fair"})),
        Step::call("open_template", json!({"name": "yours/Kiosk signs"})),
        Step::say("Here it is."),
    ];
    let app = app("own-template", steps).await;
    let folder = app.engine.templates_folder().unwrap();
    let mut graph = graft_core::graph::GraphDoc::new("x");
    graph.meta.description = "for the winter fair".into();
    let bin = Bin::Folder(folder.join("trash"));
    own::save(&folder, "Kiosk signs", &graph, None, false, &bin).unwrap();
    let s = ask(&app.talk(), "Open my template for the fair").await;
    let calls = tools(&s);
    let found = &calls[0].result;
    assert!(
        found.contains("yours/Kiosk signs (the user's own)") && !found.contains(".graft"),
        "{found}"
    );
    assert_eq!(calls[1].state, ToolState::Done, "{}", calls[1].result);
    assert_ne!(s.doc, app.doc);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failure_says_what_helps_and_try_again_goes_on() {
    let fails = |fails| Step {
        text: "So ".into(),
        fails: Some(fails),
        ..Step::default()
    };
    let steps = vec![
        fails(Fails::OutOfMemory),
        fails(Fails::ModelLoad),
        fails(Fails::Dependency),
        fails(Fails::Crash),
        Step::say("So it works."),
    ];
    let app = app("fails", steps).await;
    let talk = app.talk();
    talk.send("Go".into());
    for help in [
        Help::SmallerModel,
        Help::ChooseModel,
        Help::SetUp,
        Help::TryAgain,
    ] {
        let s = ended(&talk).await;
        assert!(
            matches!(&last(&s).end, Some(End::Failed(f)) if f.help == help),
            "{:?}",
            last(&s).end
        );
        assert_eq!(text(&s), "So ");
        talk.go_on();
    }
    let s = ended(&talk).await;
    assert_eq!(
        (text(&s).as_str(), &last(&s).end),
        ("So it works.", &Some(End::Answered))
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_that_does_not_fit_is_cut_and_asked_again() {
    let full = || Step {
        fails: Some(Fails::Context),
        ..Step::default()
    };
    let long = "word ".repeat(2_000);
    let mut steps: Vec<Step> = (0..8).map(|_| Step::say(&long)).collect();
    steps.extend([full(), Step::say("Fits."), full(), full(), full(), full()]);
    let app = app("cut", steps).await;
    let talk = app.talk();
    for i in 0..8 {
        let s = ask(&talk, &format!("{i}")).await;
        assert_eq!(
            (last(&s).end.as_ref(), s.first_read),
            (Some(&End::Answered), 0)
        );
    }
    let s = ask(&talk, "more").await;
    assert_eq!((text(&s).as_str(), s.chat.turns().count()), ("Fits.", 9));
    assert!(
        s.first_read > 0,
        "the window shows from where on it is read"
    );
    let s = ask(&talk, "again").await;
    assert!(matches!(&last(&s).end, Some(End::Failed(f)) if f.message.contains("too long")));
}

#[tokio::test(flavor = "multi_thread")]
async fn another_model_stops_the_answer_and_keeps_the_chat() {
    let long = "word ".repeat(400);
    let app = app(
        "switch",
        vec![slow(Step::say(&long)), Step::say("Hello again.")],
    )
    .await;
    let talk = app.talk();
    talk.send("Hello".into());
    until(&talk, "writing", |s| s.state == State::Writing).await;
    app.assistant.use_model(Choice::Listed("qwen3.5-4b".into()));
    let line = |s: &Snapshot| s.chat.entries.len() == 2 && s.state == State::Idle;
    let s = until(&talk, "the line", line).await;
    assert_eq!(last(&s).end, Some(End::Stopped));
    assert_eq!(
        s.chat.entries[1],
        Entry::Switched {
            model: "Qwen3.5 4B".into()
        }
    );
    // For the whole app, and once for the same model.
    app.assistant.use_model(Choice::Listed("qwen3.5-4b".into()));
    let s = ask(&talk, "Again").await;
    assert_eq!(
        (s.chat.entries.len(), last(&s).model.as_str()),
        (3, "Qwen3.5 4B")
    );
    let messages = app.fake.asked()[1].params["messages"]
        .as_array()
        .unwrap()
        .len();
    assert_eq!(
        messages, 4,
        "rules, Hello, what was said of the answer, Again"
    );
    let section = app.assistant.choice().to_section(true);
    assert_eq!(Choice::from(&section), app.assistant.choice());
}

#[tokio::test(flavor = "multi_thread")]
async fn chats_survive_a_restart_and_can_be_opened_renamed_and_deleted() {
    let app = app(
        "chats",
        vec![Step::say("One."), Step::say("Two."), Step::say("Three.")],
    )
    .await;
    let talk = app.talk();
    ask(&talk, "First chat").await;
    let first = talk.chat_id();
    let talk = app.assistant.new_chat(&app.doc).unwrap();
    assert_eq!(app.talk(), talk, "the new chat is the one shown");
    ask(&talk, "Second chat").await;
    let second = talk.chat_id();
    let graph = talk.snapshot().chat.head.graph;

    let again = Assistant::scripted(app.engine.clone(), Fake::default());
    let titles = || -> Vec<String> { again.chats(&graph).into_iter().map(|h| h.title).collect() };
    assert_eq!(titles(), ["Second chat", "First chat"]);
    assert_eq!(again.talk(&app.doc).unwrap().chat_id(), second);
    let talk = again.open_chat(&app.doc, &first).unwrap();
    assert_eq!(again.talk(&app.doc).unwrap(), talk);
    assert_eq!(text(&talk.snapshot()), "One.");
    again.rename_chat(&first, "Better").unwrap();
    assert_eq!(talk.snapshot().chat.head.title, "Better");
    again.delete_chat(&first).unwrap();
    // The workflow shows its newest other chat.
    assert_eq!(again.talk(&app.doc).unwrap().chat_id(), second);
    assert_eq!(titles(), ["Second chat"]);
    again.delete_chat(&second).unwrap();
    let empty = again.talk(&app.doc).unwrap();
    assert!(empty.snapshot().chat.entries.is_empty());
    assert_eq!(titles(), [""; 0]);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_written_meanwhile_is_sent_after_the_answer() {
    let long = slow(Step::say(&"word ".repeat(400)));
    let steps = vec![
        slow(Step::say("one two three")),
        Step::say("second"),
        Step::say("third"),
        long,
        Step::say("edited"),
    ];
    let app = app("next", steps).await;
    let talk = app.talk();
    talk.send("a".into());
    talk.send("b".into());
    talk.send("c".into());
    let all = |s: &Snapshot| s.state == State::Idle && s.chat.turns().count() == 3;
    let s = until(&talk, "all", all).await;
    assert_eq!(
        (last(&s).draft.text.as_str(), text(&s).as_str()),
        ("c", "third")
    );
    // After Stop it stays where the user can take it back.
    talk.send("d".into());
    until(&talk, "writing", |s| s.state == State::Writing).await;
    talk.send("e".into());
    talk.stop();
    let s = ended(&talk).await;
    assert_eq!((s.chat.waiting.len(), s.chat.turns().count()), (1, 4));
    assert_eq!(talk.take_waiting(), [Draft::from("e")]);
    // From an earlier message on, anew.
    let second = s.chat.turns().nth(1).unwrap().id.clone();
    assert!(talk.edit(&second, "other".into()));
    let s = ended(&talk).await;
    assert_eq!((s.chat.turns().count(), text(&s).as_str()), (2, "edited"));
}

#[tokio::test(flavor = "multi_thread")]
async fn the_short_answers_say_what_the_model_needs() {
    let steps = vec![
        Step::call("describe_node", json!({"type": "Sampler"})),
        Step::call("search_nodes", json!({"query": "upscale"})),
        Step::call("list_models", json!({"kind": "vae"})),
        Step::call("validate_graph", json!({})),
        Step::call("get_graph", json!({})),
        Step::call("set_selection", json!({"nodes": ["nobody"]})),
        Step::call("list_outputs", json!({"mark": "keep"})),
        Step::call(
            "mark_outputs",
            json!({"paths": ["/no/such.png"], "mark": "reject"}),
        ),
        Step::say("Done."),
    ];
    let app = app("short", steps).await;
    let s = ask(&app.talk(), "Look").await;
    let answers: Vec<&str> = tools(&s).iter().map(|u| u.result.as_str()).collect();
    for part in [
        "steps: Int = 28 (1 to 200)",
        "model: Model<A>, needed",
        "one of euler, ",
        "- latent: Latent<A>",
    ] {
        assert!(answers[0].contains(part), "{part}: {}", answers[0]);
    }
    assert!(
        answers[1].lines().count() <= 10 && answers[1].contains("pscale"),
        "{}",
        answers[1]
    );
    assert!(
        answers[2].contains("No such file on this PC") && answers[2].contains("plugin="),
        "{}",
        answers[2]
    );
    assert!(!answers[2].to_lowercase().contains("qwen3.5 9b"));
    assert_eq!(
        (answers[3], answers[4]),
        ("No problems.", "The workflow is empty.")
    );
    assert!(answers[5].contains("no node is called \"nobody\""));
    assert_eq!(answers[6], "0 kept, 0 rejected, 0 without a mark.");
    assert!(answers[7].contains("is not a saved output"));
    let bytes: usize = answers.iter().map(|a| a.len()).sum();
    assert!(bytes < 12_000, "{bytes}");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_deleted_while_it_answers_stays_deleted() {
    let long = slow(Step::say(&"word ".repeat(400)));
    let app = app("delete", vec![long, Step::say("New.")]).await;
    let talk = app.talk();
    talk.send("Hello".into());
    until(&talk, "writing", |s| s.state == State::Writing).await;
    let (id, graph) = (talk.chat_id(), talk.snapshot().chat.head.graph);
    app.assistant.delete_chat(&id).unwrap();
    // A new chat takes its place at once; the deleted one is stopped and never written again.
    let new = app.talk();
    assert_ne!(new.chat_id(), id);
    assert!(new.snapshot().chat.entries.is_empty());
    ended(&talk).await;
    assert_eq!(last(&talk.snapshot()).end, Some(End::Stopped));
    assert_eq!(app.assistant.chats(&graph), []);
    assert!(app.assistant.answering().is_empty());
    talk.send("Not here".into());
    assert!(!talk.is_running(), "a deleted chat does not go on");
    assert_eq!(text(&ask(&new, "Again").await), "New.");
    assert_eq!(app.assistant.chats(&graph).len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn the_line_of_a_new_model_stands_before_what_is_said_next() {
    let app = app("line", vec![Step::say("One."), Step::say("Two.")]).await;
    let talk = app.talk();
    ask(&talk, "a").await;
    for id in ["qwen3.5-9b", "qwen3.5-4b"] {
        app.assistant.use_model(Choice::Listed(id.into()));
    }
    talk.send("b".into());
    let whole = |s: &Snapshot| s.state == State::Idle && s.chat.entries.len() >= 3;
    until(&talk, "the line", whole).await;
    tokio::time::sleep(Duration::from_millis(200)).await;
    let s = talk.snapshot();
    let kinds: Vec<&str> = (s.chat.entries.iter())
        .map(|e| match e {
            Entry::Turn(t) => t.draft.text.as_str(),
            Entry::Switched { model } => model.as_str(),
        })
        .collect();
    assert_eq!((kinds[0], *kinds.last().unwrap()), ("a", "b"));
    assert!(
        kinds[1..kinds.len() - 1].contains(&"Qwen3.5 4B"),
        "{kinds:?}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn the_first_letter_loads_the_model_and_reads_the_chat() {
    let app = app("prepare", vec![Step::say("One."), Step::say("Two.")]).await;
    let talk = app.talk();
    ask(&talk, "a").await;
    talk.prepare();
    let began = Instant::now();
    while app.fake.asked().len() < 2 {
        assert!(began.elapsed().as_secs() < 20);
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(talk.snapshot().state, State::Idle, "nothing shows of it");
    // Sent before it is ready: one after the other, and both read the same start.
    let s = ask(&talk, "b").await;
    assert_eq!(text(&s), "Two.");
    let asked = app.fake.asked();
    assert!(asked[1].entry.ends_with(":prepare") && asked[2].entry.ends_with(":step"));
    let read = |i: usize| asked[i].params["messages"].as_array().unwrap().clone();
    assert_eq!(read(1).len(), 3);
    assert_eq!(read(1)[..], read(2)[..3]);
    assert_eq!(asked[1].params["tools"], asked[2].params["tools"]);
}

#[tokio::test(flavor = "multi_thread")]
async fn getting_ready_leaves_a_run_alone() {
    let (server, url) = silent().await;
    let app = app("prepare-run", vec![request(&url), Step::say("There.")]).await;
    let talk = app.talk();
    ask(&talk, "Add it").await;
    let asked = app.fake.asked().len();
    // The user's own run.
    let origin = graft_core::graph::Origin::Ui;
    let run = json!({"source": {"kind": "doc", "doc": app.doc}, "origin": origin});
    app.engine
        .run(serde_json::from_value(run).unwrap())
        .await
        .unwrap();
    let (_connection, _) = server.accept().await.unwrap();
    talk.prepare();
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(app.fake.asked().len(), asked);
}

#[tokio::test(flavor = "multi_thread")]
async fn an_answer_longer_than_a_step_goes_on_with_more_room() {
    let length = |text: &str| Step {
        fails: Some(Fails::Length),
        ..Step::say(text)
    };
    let steps = vec![
        length("one two "),
        Step::say("one two three"),
        length("a "),
        length("a b "),
        Step::say("a b c"),
    ];
    let app = app("length", steps).await;
    let talk = app.talk();
    let s = ask(&talk, "Count").await;
    assert_eq!(
        (text(&s).as_str(), &last(&s).end),
        ("one two three", &Some(End::Answered))
    );
    let asked = app.fake.asked();
    let most = |i: usize| asked[i].params["new_tokens"].as_u64().unwrap();
    assert!(most(1) >= 2 * most(0), "{} and {}", most(0), most(1));
    assert_eq!(asked[1].so_far["answer"], "one two ");
    // Twice in a row: it asks before it writes on.
    let s = ask(&talk, "Letters").await;
    assert_eq!(
        (text(&s).as_str(), &last(&s).end),
        ("a b ", &Some(End::Limit))
    );
    talk.go_on();
    assert_eq!(text(&ended(&talk).await), "a b c");
}

#[tokio::test(flavor = "multi_thread")]
async fn many_calls_at_once_stay_within_the_limit() {
    let call = |id: String| crate::fake::Call {
        name: "edit_graph".into(),
        arguments: json!({"ops": [{"op": "add_node", "id": id, "type": "String"}]}),
    };
    let step = |from: usize| Step {
        calls: (from..from + 8).map(|i| call(format!("n{i:02}"))).collect(),
        ..Step::default()
    };
    let app = app(
        "batch",
        vec![step(0), step(8), step(16), Step::say("Done.")],
    )
    .await;
    let talk = app.talk();
    let s = ask(&talk, "Add many").await;
    assert_eq!(last(&s).end, Some(End::Limit));
    assert_eq!(app.nodes(&app.doc).await.len(), 20);
    let left: Vec<&ToolUse> = tools(&s)
        .into_iter()
        .filter(|u| u.state == ToolState::Stopped)
        .collect();
    assert_eq!(left.len(), 4);
    assert!(
        left[0].result.contains("Call it again"),
        "{}",
        left[0].result
    );
    talk.go_on();
    let s = ended(&talk).await;
    assert_eq!(last(&s).end, Some(End::Answered));
    let answers = |m: &Value| {
        m.as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "tool")
            .count()
    };
    assert_eq!(
        answers(&app.fake.asked()[3].params["messages"]),
        24,
        "every call has its answer"
    );
}

/// A template of 23 nodes laid out in three named stages and its tab named, in one turn that one
/// Undo takes back. Nothing but the arrangement and the title changes.
#[tokio::test(flavor = "multi_thread")]
async fn a_turn_tidies_a_template_into_three_named_stages() {
    let stage = |name: &str, ids: &[&str]| json!({"name": name, "nodes": ids});
    let stages = json!([
        stage(
            "First pass",
            &[
                "n_model", "n_te", "n_seed", "n_latent", "n_pos", "n_lora", "n_keep", "n_shift",
                "n_sample"
            ]
        ),
        stage(
            "Upscale",
            &[
                "n_vae", "n_split1", "n_clip1", "n_up", "n_upclip", "n_encode", "n_join"
            ]
        ),
        stage(
            "Refine and save",
            &[
                "n_avae",
                "n_refine",
                "n_split",
                "n_decode",
                "n_adecode",
                "n_clip",
                "n_save"
            ]
        ),
    ]);
    let steps = vec![
        Step::call("open_template", json!({"name": "h3-regenerate-2k"})),
        Step::call(
            "tidy_workflow",
            json!({"stages": stages, "name": "Regenerate tidied"}),
        ),
        Step::say("It is tidy now."),
    ];
    let app = app("tidy", steps).await;
    let talk = app.talk();
    let s = ask(&talk, "Put it in three stages").await;
    let tidy = tools(&s)[1];
    assert_eq!(tidy.state, ToolState::Done, "{}", tidy.result);
    assert!(
        tidy.result
            .starts_with("Tidied the workflow: 23 nodes in 3 stages.\n- First pass: n_"),
        "{}",
        tidy.result
    );
    assert!(
        tidy.result.contains("\n- Refine and save: "),
        "{}",
        tidy.result
    );
    assert!(
        tidy.result
            .ends_with("Renamed the tab to \"Regenerate tidied\"."),
        "{}",
        tidy.result
    );
    let (_, after) = app.engine.get_graph(s.doc.clone()).await.unwrap();
    let frames = &after
        .scope_layout(&graft_core::graph::Scope::Root)
        .unwrap()
        .frames;
    let mut titles: Vec<&str> = frames.values().map(|f| f.title.as_str()).collect();
    titles.sort_unstable();
    assert_eq!(titles, ["First pass", "Refine and save", "Upscale"]);
    // Not asked for rows, the stages stand side by side, left to right, in the order named.
    let rect = |title: &str| frames.values().find(|f| f.title == title).unwrap().rect;
    let order = [rect("First pass"), rect("Upscale"), rect("Refine and save")];
    for pair in order.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(a[0] + a[2] < b[0], "columns: {a:?} then {b:?}");
        assert_eq!(a[1], b[1], "the stages start at one top");
    }
    assert_eq!(after.meta.title, "Regenerate tidied");
    talk.undo(&last(&s).id);
    let (_, back) = app.engine.get_graph(s.doc.clone()).await.unwrap();
    assert_eq!(
        back.nodes, after.nodes,
        "links, inputs, modes and titles were never touched"
    );
    assert!(
        back.scope_layout(&graft_core::graph::Scope::Root)
            .unwrap()
            .frames
            .is_empty()
    );
    assert_ne!(back.meta.title, "Regenerate tidied");
    assert_ne!(back.layout, after.layout, "every place back");
}

/// A saved workflow's file is renamed after a question in the chat, as the tab's Rename does.
#[tokio::test(flavor = "multi_thread")]
async fn renaming_a_saved_workflow_asks_in_the_chat_first() {
    let steps = vec![
        Step::call("tidy_workflow", json!({"name": "Mine"})),
        Step::call("tidy_workflow", json!({"name": "Yours"})),
        Step::say("Renamed."),
    ];
    let app = app("tidy-saved", steps).await;
    let saved = app.dir.join("first.graft");
    app.engine
        .save_document(app.doc.clone(), Some(saved.clone()))
        .await
        .unwrap();
    let talk = app.talk();
    talk.send("Call it Mine".into());
    let mut answered = String::new();
    for yes in [true, false] {
        // The chat shows an answered question until the engine's word that it is resolved arrives: wait for the next one.
        let s = until(
            &talk,
            "question",
            |s| matches!(&s.state, State::Question(q) if q.id != answered),
        )
        .await;
        let State::Question(q) = s.state else {
            unreachable!()
        };
        assert!(
            matches!(q.kind, graft_core::ApprovalKind::RenameFile { .. }),
            "{q:?}"
        );
        talk.answer(&q.id, yes, false);
        answered = q.id.clone();
        if yes {
            until(&talk, "renamed", |s| {
                tools(s).first().is_some_and(|t| t.state == ToolState::Done)
            })
            .await;
        }
    }
    let s = ended(&talk).await;
    let (first, second) = (tools(&s)[0], tools(&s)[1]);
    assert_eq!(first.result, "Renamed the tab to \"Mine\".");
    assert!(app.dir.join("Mine.graft").is_file() && !saved.exists());
    assert!(
        second.result.starts_with("The file was not renamed: "),
        "{}",
        second.result
    );
    assert!(!app.dir.join("Yours.graft").exists());
}

#[tokio::test(flavor = "multi_thread")]
async fn another_chat_can_be_shown_while_an_answer_goes_on_in_its_own() {
    let first_step = Step {
        text: "word ".repeat(12),
        ..slow(add("kept"))
    };
    let app = app("other-chat", vec![first_step, Step::say("Done.")]).await;
    let first = app.talk();
    first.send("Add one".into());
    until(&first, "writing", |s| s.state == State::Writing).await;
    // New chat: shown at once, empty, and the answer goes on.
    let second = app.assistant.new_chat(&app.doc).unwrap();
    assert_eq!(app.talk(), second);
    assert!(second.snapshot().chat.entries.is_empty());
    assert_eq!(second.snapshot().state, State::Idle);
    assert!(first.is_running());
    let busy: Vec<String> = app
        .assistant
        .answering()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    assert_eq!(busy, [first.chat_id()]);
    // Back while it answers: the same talk, still at work; it ends as it would have.
    let back = app.assistant.open_chat(&app.doc, &first.chat_id()).unwrap();
    assert_eq!(back, first);
    assert_eq!(app.talk(), first);
    let s = ended(&first).await;
    assert_eq!(last(&s).end, Some(End::Answered));
    assert!(text(&s).ends_with("Done."), "{}", text(&s));
    assert_eq!(app.nodes(&app.doc).await, ["kept"]);
    // Read again from its file after another chat was shown: its Undo is still there.
    app.assistant.new_chat(&app.doc).unwrap();
    let again = app.assistant.open_chat(&app.doc, &first.chat_id()).unwrap();
    assert_ne!(again, first, "read from its file");
    let turn = last(&s).id.clone();
    assert_eq!(text(&again.snapshot()), text(&s));
    assert_eq!(again.edits(&turn), TurnEdits::Newest);
    again.undo(&turn);
    assert!(app.nodes(&app.doc).await.is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_message_in_another_chat_waits_for_the_model_and_is_answered_after() {
    let steps = vec![
        slow(Step::say("one two three four five")),
        Step::say("second"),
    ];
    let app = app("waits", steps).await;
    let first = app.talk();
    first.send("a".into());
    until(&first, "writing", |s| s.state == State::Writing).await;
    let second = app.assistant.new_chat(&app.doc).unwrap();
    second.send("b".into());
    assert_eq!(second.snapshot().state, State::Queued);
    let busy = app.assistant.answering();
    assert!(
        busy.contains(&(second.chat_id(), State::Queued)),
        "{busy:?}"
    );
    assert_eq!(app.assistant.at_work(), Some(first.clone()));
    let s = ended(&second).await;
    assert_eq!(text(&s), "second");
    let s = first.snapshot();
    assert_eq!(last(&s).end, Some(End::Answered));
    assert_eq!(text(&s), "one two three four five");
    assert_ne!(first.chat_id(), second.chat_id());
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_of_a_workflow_that_is_not_open_is_read_only_until_it_goes_on_here() {
    let steps = vec![Step::say("There."), Step::say("Here.")];
    let app = app("gone", steps).await;
    // A chat about a workflow that was never saved, and is closed now.
    let other = open(&app.engine, "elsewhere").await;
    let there = app.assistant.talk(&other).unwrap();
    ask(&there, "About the other").await;
    let id = there.chat_id();
    assert_eq!(there.head().path, None);
    app.engine.close_document(&other).unwrap();
    let file = app.dir.join("mine.graft");
    let file = app
        .engine
        .save_document(app.doc.clone(), Some(file))
        .await
        .unwrap();
    let shown = app.assistant.open_chat(&app.doc, &id).unwrap();
    let s = shown.snapshot();
    assert!(s.read_only);
    assert_eq!(text(&s), "There.");
    shown.send("Not sent".into());
    assert!(!shown.is_running());
    assert_eq!(shown.snapshot().chat.turns().count(), 1, "nothing is sent");
    assert!(!shown.edit(&last(&s).id, "Not sent".into()));
    // "Continue in this workflow": linked to the one on screen, and written so.
    shown.continue_here().unwrap();
    let mine = app.engine.get_graph(app.doc.clone()).await.unwrap().1;
    let s = shown.snapshot();
    assert!(!s.read_only);
    assert_eq!(s.chat.head.graph, mine.id);
    assert_eq!(s.chat.head.path.as_deref(), Some(file.as_path()));
    assert_eq!(
        s.chat.head.workflow, "mine",
        "named as its tab: by its file"
    );
    let stored = &app.assistant.chats(&mine.id)[0];
    assert_eq!(
        (stored.id.as_str(), stored.graph.as_str()),
        (id.as_str(), mine.id.as_str())
    );
    let again = Chats::new(&app.engine.config.data_dir).load(&id).unwrap();
    assert_eq!(again.head.path.as_deref(), Some(file.as_path()));
    assert_eq!(text(&ask(&shown, "Go on").await), "Here.");
}

/// A chat as v0.1.3 wrote it (version 1); GRAPH and ID are filled in.
const V013_CHAT: &str = concat!(
    r#"{"version":1,"id":"ID","graph":"GRAPH","workflow":"migrate","title":"Make it wider","created":"2026-12-20T10:00:00Z","updated":"2026-12-20T10:05:00Z"}"#,
    "\n",
    r#"{"entry":"turn","id":"0193e6a0-0000-7000-8000-00000000000a","draft":{"text":"Make it wider","pictures":[],"nodes":[]},"model":"Qwen3.5 9B","parts":[{"part":"thinking","text":"The width."},{"part":"tool","name":"edit_graph","step":0,"arguments":{"ops":[{"op":"set_input","to":"n:width","value":1536}]},"state":"done","result":"Changed n.width.","pictures":[],"jobs":[],"seconds":0.25},{"part":"text","text":"It is **1536** wide now."}],"end":{"end":"answered"},"changes":1,"tokens":42,"writing_seconds":1.5}"#,
    "\n",
    r#"{"entry":"switched","model":"Qwen3.5 4B"}"#,
    "\n",
    r#"{"entry":"turn","id":"0193e6a0-0000-7000-8000-00000000000b","draft":{"text":"And taller?","pictures":["/p/a.png"],"nodes":["n"]},"model":"Qwen3.5 4B","parts":[{"part":"text","text":"Stopped here"}],"end":{"end":"stopped"},"changes":0,"tokens":3,"writing_seconds":0.5}"#,
    "\n"
);

/// The head of a chat as v0.1.3 reads it: a file v0.1.4 writes must still be read there.
#[derive(serde::Deserialize)]
struct V013Head {
    version: u32,
    id: String,
    graph: String,
    #[allow(dead_code)]
    workflow: String,
    #[serde(default)]
    #[allow(dead_code)]
    path: Option<PathBuf>,
    #[serde(default)]
    title: String,
    #[allow(dead_code)]
    created: String,
    #[allow(dead_code)]
    updated: String,
}

/// A chat of 0.1.6 with `turns` finished turns of ten calls each, as its file has it.
fn long_chat(id: &str, graph: &str, turns: usize) -> String {
    let result = "a result of some length, ".repeat(160);
    let head = json!({"version": 1, "id": id, "graph": graph, "workflow": "w", "title": "long", "created": "2026-12-21T10:00:00Z", "updated": "2026-12-21T10:00:00Z"});
    let mut out = format!("{head}\n");
    for turn in 0..turns {
        let calls: String = (0..10)
            .map(|step| {
                format!(
                    r#"{{"part":"tool","name":"get_graph","step":{step},"arguments":{{"at":{step}}},"state":"done","result":"{result}","pictures":[],"jobs":[],"seconds":0.5}},"#
                )
            })
            .collect();
        out.push_str(&format!(
            r#"{{"entry":"turn","id":"turn-{turn}","draft":{{"text":"Question {turn}","pictures":[],"nodes":[]}},"model":"M","parts":[{calls}{{"part":"text","text":"Answer {turn}"}}],"end":{{"end":"answered"}},"changes":0,"tokens":12,"writing_seconds":0.25}}"#
        ));
        out.push('\n');
    }
    out
}

/// What the window is given while an answer goes on shares the turns that are over.
#[tokio::test(flavor = "multi_thread")]
async fn a_snapshot_of_a_long_chat_copies_only_the_turn_that_goes_on() {
    let words = Step {
        word_ms: 20,
        ..Step::say("one two three four five six seven eight nine ten eleven twelve")
    };
    let app = app("long-chat", vec![words]).await;
    let graph = app.engine.get_graph(app.doc.clone()).await.unwrap().1.id;
    let id = uuid::Uuid::now_v7().to_string();
    let folder = app.engine.config.data_dir.join("assistant/chats");
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{id}.jsonl"));
    let old = long_chat(&id, &graph, 100);
    std::fs::write(&path, &old).unwrap();
    let talk = app.assistant.open_chat(&app.doc, &id).unwrap();
    talk.send("And now?".into());
    let writes = |s: &Snapshot| !text(s).is_empty();
    let first = until(&talk, "the first word", writes).await;
    let said = text(&first);
    let later = until(&talk, "more", |s| text(s).len() > said.len()).await;
    let end = ended(&talk).await;
    let turns = |s: &Snapshot| s.chat.turns().map(std::ptr::from_ref).collect::<Vec<_>>();
    let (a, b, c) = (turns(&first), turns(&later), turns(&end));
    assert_eq!((a.len(), b.len(), c.len()), (101, 101, 101));
    assert!(a[..100] == b[..100], "the finished turns are not copied");
    assert!(
        a[..100] == c[..100],
        "nor when the answer is over and written"
    );
    // Each stays what it was when it was taken.
    assert_eq!(text(&first), said);
    assert_ne!(a[100], b[100]);
    // What was there is in the file as it was, byte for byte.
    let new = std::fs::read_to_string(&path).unwrap();
    let lines = |t: &str| {
        t.lines()
            .skip(1)
            .take(100)
            .map(str::to_owned)
            .collect::<Vec<_>>()
    };
    assert_eq!(new.lines().count(), 102);
    assert!(lines(&new) == lines(&old));
}

#[tokio::test(flavor = "multi_thread")]
async fn a_chat_of_v013_is_listed_opens_goes_on_renames_and_deletes() {
    let app = app("migrate", vec![Step::say("Wider still.")]).await;
    let graph = app.engine.get_graph(app.doc.clone()).await.unwrap().1.id;
    let id = uuid::Uuid::now_v7().to_string();
    let folder = app.engine.config.data_dir.join("assistant/chats");
    std::fs::create_dir_all(&folder).unwrap();
    let path = folder.join(format!("{id}.jsonl"));
    let old = V013_CHAT.replace("ID", &id).replace("GRAPH", &graph);
    std::fs::write(&path, &old).unwrap();
    let heads = app.assistant.chats(&graph);
    assert_eq!(heads.len(), 1);
    assert_eq!(
        (heads[0].id.as_str(), heads[0].title.as_str()),
        (id.as_str(), "Make it wider")
    );
    // It is the chat the workflow opens with, as it was.
    let talk = app.talk();
    let s = talk.snapshot();
    assert_eq!(
        (s.chat.head.id.as_str(), s.chat.entries.len()),
        (id.as_str(), 3)
    );
    assert!(!s.read_only);
    assert_eq!(
        talk.edits("0193e6a0-0000-7000-8000-00000000000a"),
        TurnEdits::None
    );
    // A turn added: what was there stays byte for byte.
    assert_eq!(text(&ask(&talk, "Wider?").await), "Wider still.");
    let new = std::fs::read_to_string(&path).unwrap();
    let (old_lines, new_lines): (Vec<&str>, Vec<&str>) =
        (old.lines().collect(), new.lines().collect());
    assert_eq!(new_lines.len(), 5);
    assert_eq!(new_lines[1..4], old_lines[1..4]);
    // v0.1.3 reads what v0.1.4 wrote.
    let head: V013Head = serde_json::from_str(new_lines[0]).unwrap();
    assert_eq!(
        (head.version, head.id.as_str(), head.graph.as_str()),
        (1, id.as_str(), graph.as_str())
    );
    for line in &new_lines[1..] {
        serde_json::from_str::<Entry>(line).unwrap();
    }
    app.assistant.rename_chat(&id, "Wider").unwrap();
    let head: V013Head = serde_json::from_str(
        std::fs::read_to_string(&path)
            .unwrap()
            .lines()
            .next()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(head.title, "Wider");
    app.assistant.delete_chat(&id).unwrap();
    assert!(!path.exists());
    assert_eq!(app.assistant.chats(&graph), []);
}

/// Another program's question is answered in the dialog while the chat asks its own: the chat goes on asking.
#[tokio::test(flavor = "multi_thread")]
async fn the_card_stays_when_another_question_is_answered() {
    let (_server, url) = silent().await;
    let steps = vec![request(&url), Step::call("run", json!({}))];
    let app = app("other-question", steps).await;
    let talk = app.talk();
    talk.send("Send it".into());
    let s = until(&talk, "question", |s| matches!(s.state, State::Question(_))).await;
    let State::Question(q) = s.state else {
        unreachable!()
    };
    let other = graft_core::ApprovalRequest {
        id: "another".into(),
        kind: graft_core::ApprovalKind::SyncEnvironment { env: "core".into() },
        summary: "another question".into(),
        details: Value::Null,
        origin: graft_core::graph::Origin::Cli,
    };
    let engine = app.engine.clone();
    let asking = tokio::spawn(async move { engine.request_approval_with(other, None).await });
    let no = || graft_core::ApprovalDecision::Denied { reason: None };
    while !asking.is_finished() {
        app.engine.resolve_approval("another", no());
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(200)).await;
    let now = talk.snapshot().state;
    assert!(
        matches!(&now, State::Question(a) if a.id == q.id),
        "{now:?}"
    );
    talk.stop();
    ended(&talk).await;
}

//! A new client and the Graft of a release before: what the old one cannot read, or would run without what was asked, is
//! never sent to it.

use crate::{client::IpcEngine, endpoint::endpoint_for, messages::*, server::listen, token};
use graft_core::{graph::*, *};
use graft_protocol::framing::{read_frame_async, write_frame_async};
use interprocess::local_socket::tokio::prelude::*;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

/// Serves one client as a Graft of protocol 1.`minor` and writes down what it is asked.
async fn older(tag: &str, minor: u16) -> (IpcEngine, Arc<Mutex<Vec<&'static str>>>) {
    older_with(tag, minor, |_| serde_json::json!([])).await
}

/// [`older`] that answers each call with this.
async fn older_with(
    tag: &str,
    minor: u16,
    answer: fn(&str) -> serde_json::Value,
) -> (IpcEngine, Arc<Mutex<Vec<&'static str>>>) {
    let dir = std::env::temp_dir().join(format!("go-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("run")).unwrap();
    let endpoint = endpoint_for(&dir, true, None, "test");
    token::create(&dir).unwrap();
    let listener = listen(&endpoint, Duration::ZERO).await.unwrap();
    let asked: Arc<Mutex<Vec<&'static str>>> = Arc::default();
    let log = asked.clone();
    tokio::spawn(async move {
        let stream = listener.accept().await.unwrap();
        let (mut rx, mut tx) = (&stream, &stream);
        let _ = read_frame_async::<_, ClientMsg>(&mut rx, MAX_FRAME).await;
        let version = (IPC_VERSION.0, minor);
        let welcome = ServerMsg::Welcome {
            version,
            headless: false,
        };
        write_frame_async(&mut tx, &welcome).await.unwrap();
        while let Ok(Some(m)) = read_frame_async::<_, ClientMsg>(&mut rx, MAX_FRAME).await {
            let ClientMsg::Request { id, call } = m else {
                continue;
            };
            log.lock().unwrap().push(call.name());
            let result = Ok(answer(call.name()));
            let answer = ServerMsg::Response { id, result };
            write_frame_async(&mut tx, &answer).await.unwrap();
        }
    });
    let found = crate::client::handshake_at(&endpoint, &dir, "test", None).await;
    let found = found.unwrap().expect("somebody listens");
    let engine = IpcEngine::over(&dir, "test", None, found);
    let _ = std::fs::remove_dir_all(&dir);
    (engine, asked)
}

fn request(hold: Hold) -> RunRequest {
    RunRequest {
        source: GraphSource::Recipe { slug: "a".into() },
        inputs: Default::default(),
        set: Vec::new(),
        targets: Default::default(),
        count: 1,
        priority: 0,
        approvals: Vec::new(),
        cache: Default::default(),
        hold,
        values: Default::default(),
        origin: Origin::Cli,
    }
}

/// Every call this protocol brought, and the run that holds something.
async fn new_calls(e: &IpcEngine) -> Vec<(&'static str, Option<String>)> {
    let doc = || DocId("d".into());
    let held = |requests, files| request(Hold { requests, files });
    let check = CheckRequest {
        source: GraphSource::Doc { doc: doc() },
        level: Some(CheckLevel::Structural),
        targets: RunTargets::Nodes(vec!["n".into()]),
        hold: Hold::default(),
    };
    let import = ImportModel {
        path: "/a.safetensors".into(),
        kind: None,
        folder: None,
        name: None,
        how: ImportHow::Move,
        start: true,
        origin: Origin::Cli,
    };
    let other = |targets: &[&str], sets: bool| RunRequest {
        targets: RunTargets::Nodes(targets.iter().map(|t| (*t).to_owned()).collect()),
        values: ValueSets {
            sets: sets.then(Default::default).into_iter().collect(),
            ..ValueSets::default()
        },
        ..request(Hold::default())
    };
    let runs = |action| RunsControl {
        action,
        jobs: vec![RunRef::Batch(JobId("j".into()))],
        state: None,
        origin: Origin::Cli,
    };
    let edits = |op: serde_json::Value| Transaction {
        ops: vec![serde_json::from_value(op).unwrap()],
        ..Transaction::default()
    };
    let copy = edits(serde_json::json!({"op": "copy_subgraph", "scope": "root", "id": "n"}));
    let sockets = edits(serde_json::json!({"op": "change_sockets", "id": "sg"}));
    let results = ResultFind {
        of: vec![ResultRef::Newest(1)],
        details: false,
        origin: Origin::Cli,
    };
    let memory = MemoryAsk {
        free: vec!["all".into()],
        origin: Origin::Cli,
    };
    let page = |query: Option<&str>, offset| OutputQuery {
        query: query.map(str::to_owned),
        offset,
        ..OutputQuery::default()
    };
    let edit = || "e_1".to_owned();
    fn why<T>(r: Result<T>) -> Option<String> {
        r.err().map(|e| e.to_string())
    }
    vec![
        ("run", why(e.run(held(true, false)).await)),
        ("run", why(e.run(held(false, true)).await)),
        ("check", why(e.check(check).await)),
        (
            "read_graph",
            why(e.read_graph(doc(), GraphQuery::default()).await),
        ),
        (
            "describe_subgraph",
            why(e.describe_subgraph(doc(), "s".into()).await),
        ),
        ("changes_since", why(e.changes_since(doc(), 3).await)),
        (
            "preview_edit",
            why(e
                .preview_edit(doc(), Transaction::default(), None, Origin::Cli)
                .await),
        ),
        ("edit_changes", why(e.edit_changes(doc(), edit()).await)),
        (
            "undo_edit",
            why(e
                .undo_edit(doc(), edit(), None, Origin::Cli, None, true)
                .await),
        ),
        (
            "find_models",
            why(e.find_models(ModelFind::default()).await),
        ),
        ("import_model", why(e.import_model(import).await)),
        ("details_files", why(e.details_files(None).await)),
        ("details_files", why(e.details_files(Some(true)).await)),
        ("run", why(e.run(other(&["n"], true)).await)),
        ("run", why(e.run(other(&["n", "n:image"], false)).await)),
        (
            "edit_graph",
            why(e.edit_graph(doc(), copy, None, Origin::Cli).await),
        ),
        (
            "edit_graph",
            why(e.edit_graph(doc(), sockets, None, Origin::Cli).await),
        ),
        (
            "list_outputs",
            why(e.list_outputs(page(Some("fox"), 0)).await),
        ),
        ("list_outputs", why(e.list_outputs(page(None, 5)).await)),
        ("find_results", why(e.find_results(results).await)),
        ("list_runs", why(e.list_runs(RunQuery::default()).await)),
        (
            "control_runs",
            why(e.control_runs(runs(RunsAction::Retry)).await),
        ),
        (
            "control_runs",
            why(e.control_runs(runs(RunsAction::Cancel)).await),
        ),
        ("run_log", why(e.run_log(JobId("j".into()), 20).await)),
        ("memory", why(e.memory(memory).await)),
        (
            "open_workflow",
            why(e.open_workflow("/a.json".into()).await),
        ),
        ("copy_document", why(e.copy_document(doc()).await)),
        (
            "compare_document",
            why(e.compare_document(doc(), CompareWith::Saved).await),
        ),
        ("list_workflows", why(e.list_workflows().await)),
        ("put_away", why(e.put_away(doc()).await)),
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_older_graft_is_not_asked_what_it_would_not_understand() {
    let (engine, asked) = older("old", PARTS_SINCE - 1).await;
    for (call, why) in new_calls(&engine).await {
        let why = why.unwrap_or_else(|| panic!("{call} was sent"));
        assert!(why.contains("older than this command"), "{call}: {why}");
    }
    assert!(asked.lock().unwrap().is_empty(), "{asked:?}");
    // What it knows still goes to it, a run that holds nothing too.
    assert!(engine.list_documents().await.unwrap().is_empty());
    assert!(
        engine
            .run(request(Hold::default()))
            .await
            .unwrap()
            .is_empty()
    );
    assert_eq!(*asked.lock().unwrap(), ["list_documents", "run"]);

    let (engine, asked) = older("older", 1).await;
    assert!(engine.storage().await.is_err() && asked.lock().unwrap().is_empty());
}

/// What an older Graft answers the calls that stand in for the new ones.
fn of_before(call: &str) -> serde_json::Value {
    let info = |doc: &str, dirty: bool| serde_json::json!({"doc": doc, "title": doc, "path": null, "revision": 1, "dirty": dirty, "active": dirty});
    match call {
        "list_documents" => serde_json::json!([info("edited", true), info("saved", false)]),
        "open_document" => serde_json::json!("opened"),
        "close_document" | "cancel" => serde_json::Value::Null,
        "job_status" => serde_json::json!({
            "job": "j1", "status": "running", "graph_title": "Fox", "nodes": {}, "current": null, "eta_ms": null,
            "error": null, "outputs": []
        }),
        _ => serde_json::json!([]),
    }
}

struct Nobody;

#[async_trait::async_trait]
impl graft_mcp::call::Caller for Nobody {
    fn name(&self) -> String {
        "test".into()
    }
    fn wants_progress(&self) -> bool {
        false
    }
    async fn progress(&self, _: f64, _: Option<f64>, _: String) {}
    async fn cancelled(&self) {
        std::future::pending().await
    }
}

/// The tools that had these calls before still work with it, but it never closes a document whose changes it would drop.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tools_use_what_an_older_graft_has() {
    use graft_mcp::assets::{Access, Reader};
    let (engine, asked) = older_with("tools", PARTS_SINCE - 1, of_before).await;
    let engine: Arc<dyn EngineApi> = Arc::new(engine);
    let access = Access::new(Reader::Here);
    let call = async |tool: &str, args: serde_json::Value| {
        let c = graft_mcp::call::Call {
            engine: &engine,
            caller: &Nobody,
            attached: true,
            doc: None,
            turn: None,
            assets: &access,
        };
        let got = graft_mcp::call_tool(&c, tool, args.as_object().cloned()).await;
        let (Ok(reply) | Err(reply)) = got.expect("a tool");
        let text = serde_json::to_value(&reply.content[0]).unwrap()["text"].to_string();
        (reply.is_error, text)
    };
    let path = std::env::temp_dir().join("old.graft");
    let (error, said) = call("open_graph", serde_json::json!({"path": path})).await;
    assert!(!error && said.contains("opened"), "{said}");
    let (error, said) = call("close_document", serde_json::json!({"doc": "saved"})).await;
    assert!(!error && !said.contains("kept"), "{said}");
    let closed = |log: &Mutex<Vec<&str>>| {
        let log = log.lock().unwrap();
        log.iter().filter(|c| **c == "close_document").count()
    };
    assert_eq!(closed(&asked), 1);
    let (error, said) = call("close_document", serde_json::json!({"doc": "edited"})).await;
    assert!(error && said.contains("unsaved changes"), "{said}");
    assert_eq!(closed(&asked), 1);
    for args in [
        serde_json::json!({"copy": "saved"}),
        serde_json::json!({"new_title": "a", "path": path}),
    ] {
        assert!(call("open_graph", args).await.0);
    }
    // A run is told and stopped as before; its log is a new call.
    let job = || serde_json::json!({"job_id": "j1"});
    let (error, said) = call("job_status", job()).await;
    assert!(!error && said.contains("running"), "{said}");
    let (error, said) = call("job_status", serde_json::json!({"job_id": "j1", "log": 20})).await;
    assert!(error && said.contains("older than this command"), "{said}");
    asked.lock().unwrap().clear();
    let (error, said) = call("cancel_job", job()).await;
    assert!(!error, "{said}");
    assert_eq!(*asked.lock().unwrap(), ["cancel"]);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_graft_of_today_is_asked_everything() {
    let (engine, asked) = older("now", PARTS_SINCE).await;
    let sent: Vec<&str> = new_calls(&engine).await.iter().map(|(c, _)| *c).collect();
    assert_eq!(*asked.lock().unwrap(), sent);
}

/// A run without `hold` looks as it did to a Graft before, and one from there is read.
#[test]
fn a_plain_run_says_nothing_of_holding() {
    let json = serde_json::to_value(request(Hold::default())).unwrap();
    assert!(
        json.get("hold").is_none() && json.get("values").is_none(),
        "{json}"
    );
    let back: RunRequest = serde_json::from_value(json).unwrap();
    assert!(back.hold.is_none());
}

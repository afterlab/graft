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
            let result = Ok(serde_json::json!([]));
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
    assert!(json.get("hold").is_none(), "{json}");
    let back: RunRequest = serde_json::from_value(json).unwrap();
    assert!(back.hold.is_none());
}

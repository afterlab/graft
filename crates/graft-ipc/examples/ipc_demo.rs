//! Exercises the app IPC against the in-memory stub engine from separate processes.
//!
//! Run each subcommand in its own process with the same `GRAFT_DATA_DIR`:
//!
//! ```text
//! ipc_demo serve [--headless] [secs]   serve the stub engine (exits after a handover or secs)
//! ipc_demo attach                      attach, edit, select, run, stream events, ask for approval
//! ipc_demo badtoken                    connect with a wrong token (refused)
//! ipc_demo watch [secs]                attach and list documents twice a second (survives a handover)
//! ipc_demo run                         queue a run and return at once
//! ipc_demo takeover [secs]             what a starting GUI does: take over from a headless engine, then serve
//! ```

use graft_core::graph::{Item, Origin, SelectOp, Transaction};
use graft_core::*;
use graft_ipc::{IpcEngine, IpcServer, ServeOptions, Takeover, handover};
use stub::StubEngine;

#[path = "common/stub.rs"]
mod stub;
use std::{path::PathBuf, sync::Arc, time::Duration};

fn say(who: &str, what: impl std::fmt::Display) {
    println!("[{who}] {what}");
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let data_dir = PathBuf::from(
        std::env::var("GRAFT_DATA_DIR").expect("set GRAFT_DATA_DIR to a scratch directory"),
    );
    let secs = |i: usize, default: u64| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
    match args.first().map(String::as_str) {
        Some("serve") => {
            let headless = args.iter().any(|a| a == "--headless");
            let wait = args.iter().find_map(|a| a.parse().ok()).unwrap_or(60);
            serve(&data_dir, headless, wait).await
        }
        Some("attach") => attach(&data_dir).await,
        Some("badtoken") => badtoken(&data_dir).await,
        Some("run") => start_run(&data_dir).await,
        Some("watch") => watch(&data_dir, secs(1, 10)).await,
        Some("takeover") => takeover(&data_dir, secs(1, 5)).await,
        _ => {
            eprintln!("usage: ipc_demo serve|attach|badtoken|watch|takeover (see the file header)");
            std::process::exit(4)
        }
    }
}

async fn serve(data_dir: &std::path::Path, headless: bool, wait: u64) -> std::io::Result<()> {
    let who = if headless {
        "headless-engine"
    } else {
        "app-engine"
    };
    let engine = StubEngine::new(&data_dir.join("out"), headless);
    // A document that exists before anybody attaches, dirty so a handover has something to save.
    let doc = engine
        .open_document(DocSource::New {
            title: "Opened before attach".into(),
        })
        .await
        .expect("open");
    engine
        .edit_graph(doc, Transaction::default(), None, Origin::Ui)
        .await
        .expect("edit");
    let opts = ServeOptions {
        headless,
        label: who.into(),
        ..ServeOptions::default()
    };
    let server = IpcServer::serve_with(engine, data_dir.to_path_buf(), opts).await?;
    say(
        who,
        format!(
            "serving {} (token file {})",
            server.endpoint(),
            server.token_path().file_name().unwrap().to_string_lossy()
        ),
    );
    tokio::select! {
        report = server.handed_over() => {
            say(who, format!("handover complete: lock released, {} document(s) saved", report.documents.len()));
            for d in &report.documents {
                say(who, format!("  {:?} recovery copy: {}", d.title, d.recovery.is_some()));
            }
        }
        _ = tokio::time::sleep(Duration::from_secs(wait)) => {
            say(who, "time is up, shutting down");
            server.shutdown().await;
        }
    }
    Ok(())
}

async fn attach(data_dir: &std::path::Path) -> std::io::Result<()> {
    let who = "client";
    let Some(engine) = IpcEngine::connect(data_dir, "ipc-demo").await? else {
        say(who, "nothing is listening");
        return Ok(());
    };
    say(
        who,
        format!(
            "attached to {} (headless engine: {})",
            engine.endpoint, engine.headless
        ),
    );
    let events = engine.subscribe();
    let origin = Origin::Mcp {
        client: "ipc-demo".into(),
    };

    let docs = engine.list_documents().await.expect("list");
    say(
        who,
        format!(
            "list_documents -> {:?}",
            docs.iter()
                .map(|d| (&d.doc.0, &d.title, d.revision, d.dirty))
                .collect::<Vec<_>>()
        ),
    );
    let doc = docs[0].doc.clone();
    let tx = Transaction {
        label: Some("Agent: add a node".into()),
        ..Transaction::default()
    };
    let applied = engine
        .edit_graph(doc.clone(), tx, None, origin.clone())
        .await
        .expect("edit");
    say(who, format!("edit_graph -> revision {}", applied.revision));
    let stale = engine
        .edit_graph(doc.clone(), Transaction::default(), Some(0), origin.clone())
        .await;
    say(
        who,
        format!(
            "edit_graph with a stale base -> {}",
            stale.err().map(|e| e.to_string()).unwrap_or_default()
        ),
    );
    let item = Item::Node(graph::Scope::Root, "n1".into());
    let sel = engine
        .set_selection(doc.clone(), SelectOp::Set(vec![item]), origin.clone())
        .await
        .expect("select");
    say(who, format!("set_selection -> {} item(s)", sel.items.len()));

    let req = RunRequest {
        source: GraphSource::Doc { doc: doc.clone() },
        inputs: Default::default(),
        set: vec![],
        targets: RunTargets::AllOutputs,
        count: 1,
        priority: 0,
        approvals: vec![],
        cache: CacheMode::default(),
        hold: Default::default(),
        values: Default::default(),
        origin: origin.clone(),
    };
    let jobs = engine.run(req).await.expect("run");
    say(who, format!("run -> {:?}", jobs));
    while let Ok(event) = events.recv().await {
        match &event {
            EngineEvent::Run {
                run:
                    graft_engine::RunEvent::NodeProgress {
                        node, step, total, ..
                    },
            } => say(who, format!("event node_progress {node} {step}/{total}")),
            EngineEvent::Run {
                run: graft_engine::RunEvent::JobFinished { status, .. },
            } => {
                say(who, format!("event job_finished {status:?}"));
                break;
            }
            EngineEvent::DocChanged {
                revision,
                origin,
                label,
                ..
            } => say(
                who,
                format!("event doc_changed rev {revision} origin {origin:?} label {label:?}"),
            ),
            EngineEvent::SelectionChanged { .. } => say(who, "event selection_changed"),
            other => say(
                who,
                format!(
                    "event {}",
                    serde_json::to_string(other)
                        .unwrap_or_default()
                        .chars()
                        .take(60)
                        .collect::<String>()
                ),
            ),
        }
    }
    let outputs = engine.outputs(jobs[0].clone()).await.expect("outputs");
    say(
        who,
        format!(
            "outputs -> {} file(s), {} bytes, {:?}x{:?}",
            outputs.len(),
            outputs[0].bytes,
            outputs[0].width,
            outputs[0].height
        ),
    );
    let approval = ApprovalRequest {
        id: "a1".into(),
        kind: ApprovalKind::SideEffect {
            node: "n_post".into(),
            effect: "post".into(),
            sites: Vec::new(),
            files: Vec::new(),
            at_run: false,
        },
        summary: "n_post has a side effect (post)".into(),
        details: serde_json::Value::Null,
        origin,
    };
    say(
        who,
        format!(
            "request_approval -> {:?}",
            engine.request_approval(approval).await.expect("approval")
        ),
    );
    Ok(())
}

/// Queues a run and returns at once (the job keeps running in the engine).
async fn start_run(data_dir: &std::path::Path) -> std::io::Result<()> {
    let engine = IpcEngine::connect(data_dir, "ipc-demo-run")
        .await?
        .expect("an engine is listening");
    let doc = engine.list_documents().await.expect("list")[0].doc.clone();
    let req = RunRequest {
        source: GraphSource::Doc { doc },
        inputs: Default::default(),
        set: vec![],
        targets: RunTargets::AllOutputs,
        count: 1,
        priority: 0,
        approvals: vec![],
        cache: CacheMode::default(),
        hold: Default::default(),
        values: Default::default(),
        origin: Origin::Cli,
    };
    say(
        "run",
        format!("queued {:?}", engine.run(req).await.expect("run")),
    );
    Ok(())
}

async fn badtoken(data_dir: &std::path::Path) -> std::io::Result<()> {
    match IpcEngine::connect_with_token(data_dir, "ipc-demo-intruder", &"ab".repeat(32)).await {
        Err(e) => say("intruder", format!("refused: {:?}: {e}", e.kind())),
        Ok(Some(_)) => say("intruder", "ATTACHED (this must not happen)"),
        Ok(None) => say("intruder", "nothing is listening"),
    }
    Ok(())
}

async fn watch(data_dir: &std::path::Path, secs: u64) -> std::io::Result<()> {
    let who = "agent-session";
    let Some(engine) = IpcEngine::connect(data_dir, "ipc-demo-watch").await? else {
        say(who, "nothing is listening");
        return Ok(());
    };
    say(
        who,
        format!("attached (headless engine: {})", engine.headless),
    );
    let end = tokio::time::Instant::now() + Duration::from_secs(secs);
    let start = tokio::time::Instant::now();
    while tokio::time::Instant::now() < end {
        let line = match engine.list_documents().await {
            Ok(docs) => format!(
                "list_documents ok: {:?}",
                docs.iter().map(|d| d.title.as_str()).collect::<Vec<_>>()
            ),
            Err(e) => format!("list_documents failed: {e}"),
        };
        say(
            who,
            format!("t={:.1}s {line}", start.elapsed().as_secs_f32()),
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    Ok(())
}

async fn takeover(data_dir: &std::path::Path, secs: u64) -> std::io::Result<()> {
    let who = "app";
    let started = std::time::Instant::now();
    let outcome = handover::request(data_dir, "ipc-demo-app", Duration::from_secs(30)).await?;
    say(
        who,
        format!("handover request took {} ms", started.elapsed().as_millis()),
    );
    match &outcome {
        Takeover::NoEngine => say(who, "no engine running"),
        Takeover::AppRunning => {
            say(who, "another app instance is running; refusing to start");
            return Ok(());
        }
        Takeover::HandedOver(report) => {
            say(
                who,
                format!(
                    "took over from the headless engine; documents to open: {}",
                    report.documents.len()
                ),
            );
            for d in &report.documents {
                say(
                    who,
                    format!(
                        "  {:?} (saved path {:?}, recovery copy {})",
                        d.title,
                        d.path,
                        d.recovery.is_some()
                    ),
                );
            }
        }
    }
    let engine: Arc<StubEngine> = StubEngine::new(&data_dir.join("out"), false);
    if let Takeover::HandedOver(report) = outcome {
        for d in report.documents {
            engine
                .open_document(DocSource::New {
                    title: format!("{} (restored in the app)", d.title),
                })
                .await
                .expect("open");
        }
    }
    let opts = ServeOptions {
        label: "app".into(),
        ..ServeOptions::default()
    };
    let server = IpcServer::serve_with(engine, data_dir.to_path_buf(), opts).await?;
    say(who, format!("serving {} (lock taken)", server.endpoint()));
    tokio::time::sleep(Duration::from_secs(secs)).await;
    server.shutdown().await;
    say(who, "closed");
    Ok(())
}

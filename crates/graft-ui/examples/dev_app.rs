//! Development launcher (`--features dev`): builds a `LocalEngine` from the layered config
//! (`GRAFT_DEV_CONFIG`, `GRAFT_DATA_DIR`, …) and opens the UI on it.
//!
//! `cargo run -p graft-ui --example dev_app`
//!
//! Options:
//! - `--no-engine`: the engine-less shell (until the engine facade lands).
//! - `--demo-events`: with `--no-engine`, feed the bridge a few synthetic engine events.
//! - `--demo-run`: with `--no-engine`, feed a synthetic run over `fixtures/a5-run.graft` (queued, cached, a stepping
//!   sampler with previews, a failure), to check the node looks without a worker.
//! - `--size WxH`: initial window size in logical px.
//! - `--data-dir PATH`: where the UI keeps its layout file.
//!
//! Canvas:
//! - `--fixture`: open the synthetic 1,200-node / 1,800-wire fixture (as a document with its own
//!   node manifest, edited through the core session like any graph).
//! - `--fixture-nodes N`: the same with N nodes (`n_0000` and up).
//! - `--demo-load KIND:NODE`: NODE runs without end: `running` (a step now and then), `previews` (ten
//!   steps and five 512 px previews a second) or `flood` (a thousand steps and two thousand log lines a second, with
//!   twenty previews), to read frame times under load.
//! - `--graph FILE`: open a graph document (`.graft`).
//! - `--manifest FILE` (repeatable): an extra node manifest for the catalog (development catalogs;
//!   manifests that share a plugin name are merged).
//! - `--plugins DIR` (repeatable): a plugin folder for the catalog and the engine.
//! - `--outputs DIR`, `--viewer-drop FILE`, `--viewer-select N`: preset the output viewer (folder listed, a file delivered as dropped, list position selected).
//! - `--demo-agent SECS[:TAB]`: after SECS seconds an agent stand-in edits the document of workflow tab TAB through the engine (the agent-edit highlight).
//! - `--also-graph PATH`: open another graph document in its own workflow tab (repeatable; the first graph stays on screen).
//! - `--demo-approval SECS`: after SECS seconds an agent stand-in asks for an action that needs a yes.
//! - `--prepare-cards`: the cards of a preparation in every state, as p-0 to p-8 (a chat file names one in a tool line).
//! - `--assistant FILE`: recorded answers in place of a model for the Assistant (`graft_assistant::fake`);
//!   `--assistant-program FILE` with it has this program play Codex (`graft-scripted-agent`), which is chosen then;
//!   `--assistant-models DIR` puts the model files there that its tasks speak of, without weights.
//! - `--assistant-card "NAME:MIB"` (or `none`): the real Assistant (no recorded answers) on a PC with that card, as the
//!   driver would tell; `--assistant-demo SCENE` puts downloads and the Python setup into a state for a picture
//!   (python-needed, python-ready, running, running-model, paused, failed, python-failed, no-room, picker).
//! - `--run-widget FILE`: the Run widget shows the made-up state FILE names, with an optional place ("batch top_left");
//!   the file is read again and again, so one window makes every picture.
//! - `--assets PLACE`: opens the Assets tab: `all`, a type, `tag:<name>`, `deleted`, `asset:<name>`, `find:<words>`,
//!   `add:<file>,…` and more (`AssetsView::preset`).
//! - `--library-controls SCENE`: the shared controls of the model library in every state (`models::demo`): downloads, cards,
//!   panel (the Models panel, with an engine), question-licence, question-token, question-space.
//! - `--demo-memory PERCENT`: with `--no-engine`, how full the status bar shows VRAM and RAM.
//! - `--demo-script FILE`: play a JSON script of run events over the open graph, to check
//!   the media views that need a run without a worker: `{"steps": [...]}`, each step one of
//!   `{"wait_ms": N}`, `{"running": "NODE"}` (with `"total": 0` for a node that
//!   counts no steps; `"step"` says how far it is), `{"progress": {"node", "step", "total", "activity"}}`,
//!   `{"done": "NODE", "ms": N}`, `{"cached": "NODE"}`, `{"queued": "NODE"}`,
//!   `{"failed": "NODE", "message": "…"}` (the job ends with it),
//!   `{"stream": {"node", "port", "raw", "rate", "channels", "chunk_ms", "every_ms", "seconds"}}` (sends `raw`, a
//!   file of little-endian f32 samples, as `node_audio` chunks) and `{"outputs": {"node", "records": [{"port",
//!   "path", "mime"}]}}` (a `node_outputs` event), and `{"finish": {"node", "records": [...]}}` (the job ends with
//!   these saved files, and the steps after it belong to a new job). A job that no step ends stays open.
//! - `--run`: queue the open graph once the window is up (an evidence run; Ctrl+Enter does the same).
//! - `--plugins-window`: open Window > Plugins at launch; `--plugins-source SRC` types a git source into
//!   its "Add from git" field and lists its versions (the evidence compositor has no clipboard).
//! - `--preferences PAGE`: open Preferences at a page (general, appearance, canvas, models, performance, python or media,
//!   plugins, agents or mcp, approvals, network, keys) at launch.
//! - `--start`: open the start screen at launch (as the app does when no file is given).
//! - `--history`: show the history list from the start (also Ctrl+H on the canvas).
//! - `--zoom Z`, `--center NODE_ID|X,Y`: initial view (default: the document's saved view, else fit
//!   the whole graph).
//! - `--widgets rem|kit`: node-row controls: Graft's rem-only set (default) or gpui-kit's own.
//! - `--wire-style spline|angled|straight`: start with this wire style (default: the one kept in
//!   the canvas settings, `<data dir>/ui/canvas.json`; View › Wire style changes and keeps it).
//! - `--overlay`: show the frame-time overlay (also Ctrl+Alt+F on the canvas).
//! - `--auto-pan`: pan continuously, to read the overlay while the view moves.
//! - `--frame-log`: print the overlay readings once a second.
//! - `--probe`: print screen positions of the visible nodes, sockets, links, reroutes and frames
//!   and of the showcase and bounds-check nodes' controls, and every gesture, selection, edit
//!   (with the history size), value change, focus change and opened list.
//!
//! A flag value that cannot be read (`--zoom abc`, `--widgets fancy`, `--size 20x`) stops with a
//! usage error (exit code 2) instead of starting with the default.

use graft_core::EngineEvent;
use graft_engine::RunEvent;
use std::path::PathBuf;

/// Stop with a usage error (exit code 2) instead of starting with a default the user did not ask for.
fn usage_error(message: &str) -> ! {
    eprintln!("dev_app: {message}");
    std::process::exit(2)
}

/// The value after flag `name`, read by `parse`; a missing or unreadable value is a usage error.
fn parsed_arg<T>(name: &str, expected: &str, parse: impl Fn(&str) -> Option<T>) -> Option<T> {
    let args: Vec<String> = std::env::args().collect();
    let i = args.iter().position(|a| a == name)?;
    let Some(raw) = args.get(i + 1) else {
        usage_error(&format!("{name} needs a value: {expected}"))
    };
    match parse(raw) {
        Some(value) => Some(value),
        None => usage_error(&format!(
            "{name} {raw:?} not understood: expected {expected}"
        )),
    }
}

fn arg_value(name: &str) -> Option<String> {
    parsed_arg(name, "a value", |s| Some(s.to_owned()))
}

fn demo_feed() -> async_channel::Receiver<EngineEvent> {
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        let log = |level: &str, source: &str, message: &str| EngineEvent::Run {
            run: RunEvent::Log {
                level: level.into(),
                source: source.into(),
                message: message.into(),
            },
        };
        let feed = [
            log("info", "engine", "demo feed started"),
            EngineEvent::ModelsChanged,
            EngineEvent::Run {
                run: RunEvent::WorkerState {
                    env: "core".into(),
                    state: "starting".into(),
                },
            },
            log(
                "warn",
                "models",
                "a checkpoint folder holds a file of an unsupported family",
            ),
            EngineEvent::Run {
                run: RunEvent::WorkerState {
                    env: "core".into(),
                    state: "ready".into(),
                },
            },
            log(
                "error",
                "run",
                "example error line: out of memory while loading the model",
            ),
        ];
        for event in feed {
            std::thread::sleep(graft_tokens::timing::DEV_FEED_INTERVAL);
            if tx.send_blocking(event).is_err() {
                return;
            }
        }
        // Keep the feed open, like a live engine would.
        loop {
            std::thread::park();
        }
    });
    rx
}

/// A synthetic run over the nodes of `fixtures/a5-run.graft` (with `--no-engine`): queued, a node that finishes,
/// a cached one, the sampler stepping with previews, then a failing node. Lets the node looks be checked without a worker.
fn demo_run_feed() -> async_channel::Receiver<EngineEvent> {
    use graft_engine::{JobId, JobStatus, NodeRunState};
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        let job = JobId::fresh();
        let send = |run: RunEvent| tx.send_blocking(EngineEvent::Run { run }).is_ok();
        let state = |node: &str, state: NodeRunState| RunEvent::NodeState {
            job: job.clone(),
            node: node.into(),
            state,
        };
        let wait =
            |ticks: u32| std::thread::sleep(graft_tokens::timing::DEV_FEED_INTERVAL / 2 * ticks);
        wait(20);
        eprintln!("demo run: feed started");
        send(RunEvent::JobQueued {
            job: job.clone(),
            batch: None,
        });
        send(RunEvent::JobStarted { job: job.clone() });
        for n in ["src", "srcsave", "pp", "save", "slp"] {
            send(state(n, NodeRunState::Queued));
        }
        wait(11);
        send(state(
            "src",
            NodeRunState::Running {
                step: 0,
                total: 1,
                activity: "source".into(),
            },
        ));
        wait(4);
        send(state("src", NodeRunState::Done { ms: 312 }));
        send(state("srcsave", NodeRunState::Cached));
        let total = 200u32;
        send(state(
            "pp",
            NodeRunState::Running {
                step: 0,
                total,
                activity: "sampling".into(),
            },
        ));
        for step in 1..=total {
            send(RunEvent::NodeProgress {
                job: job.clone(),
                node: "pp".into(),
                step,
                total,
                activity: "sampling".into(),
                message: None,
            });
            if step % 6 == 0 {
                let side = 128u32;
                let rgb: Vec<u8> = (0..side * side)
                    .flat_map(|i| {
                        let (x, y) = (
                            (i % side) as f32 / side as f32,
                            (i / side) as f32 / side as f32,
                        );
                        let k = step as f32 / total as f32;
                        [
                            ((x * 255.0) * (1.0 - k) + 40.0 * k) as u8,
                            ((y * 255.0) * k) as u8,
                            (((x + y) * 127.0) * (0.4 + k)) as u8,
                        ]
                    })
                    .collect();
                send(RunEvent::NodePreview {
                    job: job.clone(),
                    node: "pp".into(),
                    step,
                    width: side,
                    height: side,
                    rgb,
                });
            }
            wait(1);
        }
        send(state("pp", NodeRunState::Done { ms: 14_000 }));
        wait(33);
        send(state(
            "save",
            NodeRunState::Failed {
                message: "disk full while saving the image".into(),
            },
        ));
        send(RunEvent::JobFinished {
            job: job.clone(),
            status: JobStatus::Failed,
            outputs: Vec::new(),
            error: None,
        });
        loop {
            std::thread::park();
        }
    });
    rx
}

/// `--demo-script FILE`: the steps of a JSON run script (see the module docs) as engine events of one job.
fn demo_script_feed(path: PathBuf) -> async_channel::Receiver<EngineEvent> {
    use graft_engine::{JobId, NodeRunState, OutputKind, OutputRecord};
    use serde_json::Value;
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| usage_error(&format!("--demo-script {}: {e}", path.display())));
    let script: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| usage_error(&format!("--demo-script {}: {e}", path.display())));
    let steps = script
        .get("steps")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        let mut job = JobId::fresh();
        let send = |run: RunEvent| tx.send_blocking(EngineEvent::Run { run }).is_ok();
        let text = |v: &Value, key: &str| {
            v.get(key)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        let number = |v: &Value, key: &str, default: f64| {
            v.get(key).and_then(Value::as_f64).unwrap_or(default)
        };
        let begin = |job: &JobId| {
            send(RunEvent::JobQueued {
                job: job.clone(),
                batch: None,
            });
            send(RunEvent::JobStarted { job: job.clone() });
        };
        // The files a step names, as what its node made.
        let records = |job: &JobId, o: &Value, kind: OutputKind| {
            let records = o.get("records").and_then(Value::as_array);
            records
                .into_iter()
                .flatten()
                .enumerate()
                .map(|(i, r)| {
                    let path = PathBuf::from(text(r, "path"));
                    OutputRecord {
                        job: job.clone(),
                        node: text(o, "node"),
                        port: text(r, "port"),
                        index: i as u32,
                        bytes: std::fs::metadata(&path).map_or(0, |m| m.len()),
                        manifest: Default::default(),
                        path,
                        mime: text(r, "mime"),
                        width: None,
                        height: None,
                        duration_ms: None,
                        kind,
                        meta: Default::default(),
                        text: None,
                        removed: false,
                    }
                })
                .collect::<Vec<_>>()
        };
        begin(&job);
        for (at, step) in steps.iter().enumerate() {
            let state = |node: String, state: NodeRunState| RunEvent::NodeState {
                job: job.clone(),
                node,
                state,
            };
            if let Some(ms) = step.get("wait_ms").and_then(Value::as_u64) {
                std::thread::sleep(std::time::Duration::from_millis(ms));
            }
            if let Some(node) = step.get("running").and_then(Value::as_str) {
                send(state(
                    node.into(),
                    NodeRunState::Running {
                        step: step.get("step").and_then(Value::as_u64).unwrap_or(0) as _,
                        total: step.get("total").and_then(Value::as_u64).unwrap_or(1) as _,
                        activity: "generating".into(),
                    },
                ));
            }
            if let Some(p) = step.get("progress") {
                send(RunEvent::NodeProgress {
                    job: job.clone(),
                    node: text(p, "node"),
                    step: number(p, "step", 0.0) as u32,
                    total: number(p, "total", 0.0) as u32,
                    activity: text(p, "activity"),
                    message: None,
                });
            }
            if let Some(node) = step.get("done").and_then(Value::as_str) {
                let ms = step.get("ms").and_then(Value::as_u64).unwrap_or(1000);
                send(state(node.into(), NodeRunState::Done { ms }));
            }
            if let Some(node) = step.get("cached").and_then(Value::as_str) {
                send(state(node.into(), NodeRunState::Cached));
            }
            if let Some(node) = step.get("queued").and_then(Value::as_str) {
                send(state(node.into(), NodeRunState::Queued));
            }
            if let Some(node) = step.get("failed").and_then(Value::as_str) {
                let message = text(step, "message");
                send(state(
                    node.into(),
                    NodeRunState::Failed {
                        message: message.clone(),
                    },
                ));
                send(RunEvent::JobFinished {
                    job: job.clone(),
                    status: graft_engine::JobStatus::Failed,
                    outputs: Vec::new(),
                    error: Some(graft_engine::ErrorSummary {
                        node: Some(node.into()),
                        kind: "worker_error".into(),
                        message,
                        detail: None,
                        fix: None,
                    }),
                });
            }
            if let Some(s) = step.get("stream") {
                let bytes = std::fs::read(text(s, "raw")).unwrap_or_default();
                let (rate, channels) = (
                    number(s, "rate", 44_100.0) as u32,
                    number(s, "channels", 2.0) as u32,
                );
                let frame = 4 * channels as usize;
                let chunk = (rate as f64 * number(s, "chunk_ms", 500.0) / 1000.0) as usize * frame;
                let end = ((rate as f64 * number(s, "seconds", f64::MAX)) as usize)
                    .saturating_mul(frame)
                    .min(bytes.len());
                for piece in bytes[..end - end % frame].chunks(chunk.max(frame)) {
                    send(RunEvent::NodeAudio {
                        job: job.clone(),
                        node: text(s, "node"),
                        port: text(s, "port"),
                        sample_rate: rate,
                        channels,
                        pcm: piece.to_vec(),
                    });
                    std::thread::sleep(std::time::Duration::from_millis(
                        number(s, "every_ms", 250.0) as u64,
                    ));
                }
            }
            if let Some(o) = step.get("outputs") {
                send(RunEvent::NodeOutputs {
                    job: job.clone(),
                    node: text(o, "node"),
                    outputs: records(&job, o, OutputKind::Preview),
                });
            }
            if let Some(o) = step.get("finish") {
                send(RunEvent::JobFinished {
                    job: job.clone(),
                    status: graft_engine::JobStatus::Succeeded,
                    outputs: records(&job, o, OutputKind::Saved),
                    error: None,
                });
                if at + 1 < steps.len() {
                    job = JobId::fresh();
                    begin(&job);
                }
            }
        }
        eprintln!("demo script: all steps sent");
        loop {
            std::thread::park();
        }
    });
    rx
}

/// `--demo-load KIND:NODE`: a node that runs without end, with as many events as KIND says.
fn demo_load_feed(spec: &str) -> async_channel::Receiver<EngineEvent> {
    use graft_engine::{JobId, NodeRunState};
    let (kind, node) = spec
        .split_once(':')
        .unwrap_or_else(|| usage_error("--demo-load needs KIND:NODE"));
    // Milliseconds between two steps and between two previews, and the log lines with each step.
    let (every, preview, lines) = match kind {
        "running" => (500, None, 0),
        "previews" => (100, Some(200), 0),
        "flood" => (1, Some(50), 2),
        _ => usage_error("--demo-load: running, previews or flood"),
    };
    let node = node.to_owned();
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        let job = JobId::fresh();
        let send = |run: RunEvent| tx.send_blocking(EngineEvent::Run { run }).is_ok();
        let total = 1000;
        std::thread::sleep(std::time::Duration::from_secs(1));
        send(RunEvent::JobQueued {
            job: job.clone(),
            batch: None,
        });
        send(RunEvent::JobStarted { job: job.clone() });
        send(RunEvent::NodeState {
            job: job.clone(),
            node: node.clone(),
            state: NodeRunState::Running {
                step: 0,
                total,
                activity: "sampling".into(),
            },
        });
        let start = std::time::Instant::now();
        for at in 1u32.. {
            let step = at % total;
            send(RunEvent::NodeProgress {
                job: job.clone(),
                node: node.clone(),
                step,
                total,
                activity: "sampling".into(),
                message: None,
            });
            for _ in 0..lines {
                send(RunEvent::Log {
                    level: "info".into(),
                    source: node.clone(),
                    message: format!("step {at} of a node that talks a lot"),
                });
            }
            if preview.is_some_and(|ms| at * every % ms == 0) {
                let side = 512u32;
                let rgb = (0..side * side)
                    .flat_map(|i| [(i % side / 2) as u8, (i / side / 2) as u8, step as u8])
                    .collect();
                send(RunEvent::NodePreview {
                    job: job.clone(),
                    node: node.clone(),
                    step,
                    width: side,
                    height: side,
                    rgb,
                });
            }
            let due = std::time::Duration::from_millis(u64::from(at) * u64::from(every));
            std::thread::sleep(due.saturating_sub(start.elapsed()));
        }
    });
    rx
}

fn has_flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

/// Every value given to a repeatable flag.
fn all_values(name: &str) -> Vec<PathBuf> {
    let args: Vec<String> = std::env::args().collect();
    let mut out = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == name {
            match args.get(i + 1) {
                Some(v) => out.push(PathBuf::from(v)),
                None => usage_error(&format!("{name} needs a value: a path")),
            }
        }
    }
    out
}

fn canvas_options() -> graft_ui::canvas::CanvasOptions {
    let defaults = graft_ui::canvas::CanvasOptions::default();
    graft_ui::canvas::CanvasOptions {
        graph: arg_value("--graph").map(PathBuf::from),
        extra_graphs: all_values("--also-graph"),
        manifests: all_values("--manifest"),
        plugins: all_values("--plugins"),
        zoom: parsed_arg("--zoom", "a positive number such as 1.0", |z| {
            z.parse::<f32>().ok().filter(|z| z.is_finite() && *z > 0.0)
        }),
        center: arg_value("--center"),
        widgets: parsed_arg(
            "--widgets",
            "rem or kit",
            graft_ui::canvas::WidgetSet::parse,
        )
        .unwrap_or(defaults.widgets),
        settings: None,
        wire_style: parsed_arg(
            "--wire-style",
            "spline, angled or straight",
            graft_ui::canvas::WireStyle::parse,
        ),
        harness: graft_ui::canvas::Harness {
            fixture: parsed_arg("--fixture-nodes", "a number of nodes", |n| {
                n.parse().ok().filter(|n| *n > 0)
            })
            .or_else(|| has_flag("--fixture").then_some(graft_ui::canvas::FIXTURE_NODES)),
            overlay: has_flag("--overlay"),
            history: has_flag("--history"),
            auto_pan: has_flag("--auto-pan"),
            frame_log: has_flag("--frame-log"),
            probe: has_flag("--probe"),
        },
    }
}

/// `--demo-agent SECS[:TAB]`: after SECS seconds a stand-in for an MCP client edits the document of the
/// open workflow TAB (0 = first) through the engine's own edit call, as an agent does: it raises the
/// sampler's steps and adds a saver wired to the source. The canvas highlights what it touched.
fn demo_agent(engine: std::sync::Arc<graft_core::LocalEngine>, spec: &str) {
    use graft_core::EngineApi;
    use graft_graph::{EditOp, Input, Origin, Scope, Transaction};
    use graft_types::{InPortRef, NodeId, NodeTypeRef, OutPortRef, PortName};
    let (secs, tab) = spec.split_once(':').map_or((spec, "0"), |(s, t)| (s, t));
    let (secs, tab): (u64, usize) = (secs.parse().unwrap_or(6), tab.parse().unwrap_or(0));
    std::thread::spawn(move || {
        // SECS seconds, counted in the token interval the dev feeds use.
        let tick = graft_tokens::timing::DEV_FEED_INTERVAL;
        std::thread::sleep(tick * (secs * 1000 / tick.as_millis() as u64) as u32);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        rt.block_on(async {
            let docs = engine.list_documents().await.unwrap_or_default();
            let Some(doc) = docs.get(tab).map(|d| d.doc.clone()) else {
                return;
            };
            let saver: NodeTypeRef = "graft.diag@1.0/SavePng".parse().expect("a node type");
            let tx = Transaction {
                label: Some("Agent: more steps and a second saver".into()),
                coalesce: None,
                ops: vec![
                    EditOp::SetInput {
                        scope: Scope::Root,
                        to: InPortRef {
                            node: NodeId::new("pp"),
                            port: PortName::new("steps"),
                        },
                        value: serde_json::json!(160),
                    },
                    EditOp::AddNode {
                        scope: Scope::Root,
                        id: Some(NodeId::new("agent_save")),
                        ty: saver,
                        inputs: [(
                            PortName::new("image"),
                            Input::Link {
                                from: OutPortRef {
                                    node: NodeId::new("src"),
                                    port: PortName::new("image"),
                                },
                            },
                        )]
                        .into(),
                        pos: Some([860.0, 210.0]),
                        title: Some("Agent saver".into()),
                        props: Default::default(),
                    },
                ],
            };
            match engine
                .edit_graph(
                    doc,
                    tx,
                    None,
                    Origin::Mcp {
                        client: "demo-agent".into(),
                    },
                )
                .await
            {
                Ok(applied) => println!("demo agent edit applied, revision {}", applied.revision),
                Err(e) => println!("demo agent edit refused: {e}"),
            }
        });
    });
}

/// `--demo-approval SECS`: after SECS seconds an agent stand-in asks for an action that needs a yes.
fn demo_approval(engine: std::sync::Arc<graft_core::LocalEngine>, secs: u64) {
    use graft_core::{ApprovalKind, ApprovalRequest, EngineApi};
    std::thread::spawn(move || {
        let tick = graft_tokens::timing::DEV_FEED_INTERVAL;
        std::thread::sleep(tick * (secs * 1000 / tick.as_millis() as u64) as u32);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let request = ApprovalRequest {
            id: "demo".into(),
            kind: ApprovalKind::SideEffect {
                node: "Post to a web hook".into(),
                effect: "network".into(),
                sites: Vec::new(),
                files: Vec::new(),
                at_run: false,
            },
            origin: graft_graph::Origin::Mcp {
                client: "demo-agent".into(),
            },
            summary: "Run a node that sends the picture to a web address".into(),
            details: Default::default(),
        };
        rt.block_on(engine.request_approval(request)).ok();
    });
}

/// `--outputs DIR`, `--viewer-drop FILE`, `--viewer-select N`: preset the output viewer (the folder it lists, a
/// file delivered as if dropped on the window, the list position selected first).
fn viewer_options() {
    let (outputs, drop, select) = (
        arg_value("--outputs"),
        arg_value("--viewer-drop"),
        arg_value("--viewer-select"),
    );
    if outputs.is_none() && drop.is_none() && select.is_none() {
        return;
    }
    graft_ui::viewer::configure(graft_ui::viewer::ViewerOptions {
        outputs_dir: outputs.map(PathBuf::from),
        drops: drop.into_iter().map(PathBuf::from).collect(),
        select_a: select.and_then(|s| s.parse().ok()),
        ..Default::default()
    });
}

fn main() {
    viewer_options();
    if let Some(answer) = arg_value("--locate-answer") {
        graft_ui::canvas::locate::preset_answer(PathBuf::from(answer));
    }
    // The model files the assistant's recorded tasks speak of, as headers without weights.
    if let Some(dir) = arg_value("--assistant-models") {
        graft_assistant::tasks::put_models(std::path::Path::new(&dir)).expect("the model files");
    }
    let no_engine = has_flag("--no-engine");
    let engine = (!no_engine).then(|| {
        let cwd = std::env::current_dir().expect("working directory");
        let mut config = graft_core::Config::load(&cwd).expect("configuration");
        // `--plugins DIR` also reaches the engine, so a development plugin can run (not only be listed).
        for dir in all_values("--plugins") {
            if !config.plugin_dirs.contains(&dir) {
                config.plugin_dirs.push(dir);
            }
        }
        // The `[media]` paths reach the UI's players and probes too (workers get them from the engine).
        graft_ui::media::ffmpeg::configure(graft_ui::media::MediaConfig {
            ffmpeg: config.media.ffmpeg.clone(),
            ffprobe: config.media.ffprobe.clone(),
        });
        graft_core::LocalEngine::start(config, false).expect("engine start")
    });
    if let (Some(engine), Some(spec)) = (&engine, arg_value("--demo-agent")) {
        demo_agent(engine.clone(), &spec);
    }
    if let (Some(engine), Some(secs)) = (&engine, arg_value("--demo-approval")) {
        demo_approval(engine.clone(), secs.parse().unwrap_or(6));
    }
    // `--prepare-cards`: one card of "Install what this workflow needs" in each of its states, as p-0 to p-8.
    if let (Some(engine), true) = (&engine, has_flag("--prepare-cards")) {
        for (at, mut card) in graft_assistant::fake::prepare::progress()
            .into_iter()
            .enumerate()
        {
            card.id = format!("p-{at}");
            engine.show_preparation(card);
        }
    }
    let window_size = parsed_arg("--size", "WxH in logical px, such as 2000x1200", |s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });
    let events = (no_engine && has_flag("--demo-events"))
        .then(demo_feed)
        .or_else(|| (no_engine && has_flag("--demo-run")).then(demo_run_feed))
        .or_else(|| arg_value("--demo-script").map(|p| demo_script_feed(PathBuf::from(p))));
    let events = events.or_else(|| arg_value("--demo-load").map(|spec| demo_load_feed(&spec)));
    graft_ui::run_with(graft_ui::Launch {
        engine,
        open: all_values("--open")
            .into_iter()
            .map(PathBuf::from)
            .collect(),
        start_screen: has_flag("--start"),
        on_quit: None,
        dev: graft_ui::dev::Presets {
            events,
            data_dir: arg_value("--data-dir").map(PathBuf::from),
            window_size,
            canvas: canvas_options(),
            // Recorded answers: a file as `graft_assistant::fake` documents it.
            assistant: parsed_arg("--assistant", "a file with recorded answers", |path| {
                let text = std::fs::read_to_string(path).ok()?;
                graft_assistant::fake::Fake::from_json(&text).ok()
            }),
            assistant_program: arg_value("--assistant-program").map(PathBuf::from),
            assistant_card: arg_value("--assistant-card").map(|spec| {
                let (name, mib) = spec.rsplit_once(':')?;
                Some((name.to_owned(), mib.parse().ok()?))
            }),
            assistant_demo: arg_value("--assistant-demo"),
            at_launch: graft_ui::dev::AtLaunch {
                run_on_start: has_flag("--run"),
                export_to: arg_value("--export-bundle").map(PathBuf::from),
                plugins_window: has_flag("--plugins-window").then(|| arg_value("--plugins-source")),
                preferences: parsed_arg(
                    "--preferences",
                    "a Preferences page, such as agents",
                    graft_ui::prefs::Page::parse,
                ),
                run_widget: arg_value("--run-widget").map(PathBuf::from),
                library_controls: arg_value("--library-controls"),
                library: arg_value("--library"),
                assets: arg_value("--assets"),
                library_card: parsed_arg("--library-card", "a name and GiB, such as RTX:16", |s| {
                    let (name, gib) = s.rsplit_once(':')?;
                    Some((name.to_owned(), gib.parse().ok()?))
                }),
                memory: parsed_arg("--demo-memory", "a percentage", |s| s.parse().ok()),
                ..Default::default()
            },
        },
    });
}

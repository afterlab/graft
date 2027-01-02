//! Dev launcher for the panels: model browser, log console, interface and recipe dialog, approval dialogs and the
//! start screen, in the whole shell, on a real engine (or a synthetic event feed).
//!
//! `cargo run -p graft-ui --example panels_app -- [options]`
//!
//! - `--start`: open the start screen at launch.
//! - `--no-engine`: no engine; `--feed log|approval` sends synthetic events instead.
//! - `--models`: open the Models panel. `--picker KIND`: open the loader picker for one model kind.
//! - `--template N`: open the Nth template (0 = first) as the engine's active document before the
//!   window opens (model slots are filled from the engine's model registry), `--graph FILE` opens a file.
//! - `--approval KIND`: after `--approval-after N` (units of the dev feed interval, default 10) the engine is asked for an approval of
//!   KIND (`download`, `install_plugin`, `sync_environment`, `side_effect`) from origin
//!   `--origin ui|mcp:NAME|cli`.
//! - `--import FILE:HOW`: after `--approval-after N` an agent asks to `copy`, `move` or `link` this model file into the
//!   model folders (`--import-kind KIND` for a pickle file); the answer is printed.
//! - `--check-templates`: validate every template against the engine's node and model registries, print the
//!   diagnostics and exit.
//! - `--plugins DIR` (repeatable): a plugin folder for the graph panel's node catalog (loader nodes).
//! - `--size WxH`, `--data-dir PATH`.
//!
//! A flag value that cannot be read stops with a usage error (exit code 2).

use graft_core::{
    ApprovalKind, ApprovalRequest, Config, DocSource, EngineApi, EngineEvent, Layers, LocalEngine,
};
use graft_engine::RunEvent;
use graft_graph::{GraphDoc, Origin};
use std::{path::PathBuf, sync::Arc};

fn usage_error(message: &str) -> ! {
    eprintln!("panels_app: {message}");
    std::process::exit(2)
}

fn args() -> Vec<String> {
    std::env::args().skip(1).collect()
}

fn value(name: &str) -> Option<String> {
    let args = args();
    let i = args.iter().position(|a| a == name)?;
    match args.get(i + 1) {
        Some(v) => Some(v.clone()),
        None => usage_error(&format!("{name} needs a value")),
    }
}

fn flag(name: &str) -> bool {
    args().iter().any(|a| a == name)
}

fn parsed<T>(name: &str, expected: &str, parse: impl Fn(&str) -> Option<T>) -> Option<T> {
    let raw = value(name)?;
    match parse(&raw) {
        Some(v) => Some(v),
        None => usage_error(&format!(
            "{name} {raw:?} not understood: expected {expected}"
        )),
    }
}

/// Every value given to a repeatable flag.
fn all_values(name: &str) -> Vec<PathBuf> {
    let args = args();
    let mut out = Vec::new();
    for (i, _) in args.iter().enumerate().filter(|(_, a)| *a == name) {
        match args.get(i + 1) {
            Some(v) => out.push(PathBuf::from(v)),
            None => usage_error(&format!("{name} needs a value: a path")),
        }
    }
    out
}

fn root() -> PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repository root")
}

/// Log lines in every level and from several sources, then an approval.
fn feed(kind: &str) -> async_channel::Receiver<EngineEvent> {
    let (tx, rx) = async_channel::unbounded();
    let kind = kind.to_owned();
    std::thread::spawn(move || {
        let log = |level: &str, source: &str, message: &str| EngineEvent::Run {
            run: RunEvent::Log {
                level: level.into(),
                source: source.into(),
                message: message.into(),
            },
        };
        let mut events = Vec::new();
        if kind == "log" {
            events.extend([
                log(
                    "info",
                    "engine",
                    "engine started: 2 plugins, 14 model files",
                ),
                log(
                    "debug",
                    "scheduler",
                    "grant: task n_ckpt (env core) models [model-a]",
                ),
                log("info", "worker:core", "starting the Python worker"),
                log(
                    "warn",
                    "models",
                    "a checkpoint folder holds a file of an unsupported family",
                ),
                log(
                    "info",
                    "worker:core",
                    "ready in 4.2 s (torch 2.x, device 0)",
                ),
                log(
                    "debug",
                    "scheduler",
                    "swap: model set changed (1 -> 2 files)",
                ),
                log("info", "run", "job j_1 queued: 1 run, 11 nodes"),
                log("info", "worker:core", "n_pos: encoded 77 tokens"),
                log(
                    "error",
                    "worker:core",
                    "n_base: out of memory while loading the model (needs 9.8 GB, 4.1 GB free)",
                ),
                log("warn", "run", "retrying with model_offload"),
                log("info", "worker:detect", "idle for 600 s, stopping"),
                log("error", "run", "job j_1 failed: out of memory"),
            ]);
        } else {
            events.push(EngineEvent::ApprovalRequested {
                req: ApprovalRequest {
                    id: "ap-1".into(),
                    kind: ApprovalKind::SyncEnvironment { env: "core".into() },
                    summary: "Set up the Python environment for the core plugin (about 3.2 GB)"
                        .into(),
                    details: serde_json::Value::Null,
                    origin: Origin::Ui,
                },
            });
        }
        for event in events {
            std::thread::sleep(graft_tokens::timing::DEV_FEED_INTERVAL);
            if tx.send_blocking(event).is_err() {
                return;
            }
        }
        loop {
            std::thread::park();
        }
    });
    rx
}

fn approval_kind(name: &str) -> ApprovalKind {
    match name {
        "download" => ApprovalKind::Download {
            url_or_repo: "example-org/example-model".into(),
            bytes: Some(6_900_000_000),
            license: Some("other: research use only".into()),
            link: Some("https://example.org/model".into()),
            gated: false,
        },
        "install_plugin" => ApprovalKind::InstallPlugin {
            name: "example.plugin".into(),
        },
        "sync_environment" => ApprovalKind::SyncEnvironment { env: "core".into() },
        "side_effect" => ApprovalKind::SideEffect {
            node: "n_post".into(),
            effect: "post_to_service".into(),
            sites: Vec::new(),
            files: Vec::new(),
            at_run: false,
        },
        other => usage_error(&format!("--approval {other:?} is not a kind")),
    }
}

/// An agent brings in a model file: the real question of the engine, and what came of it.
fn import(engine: Arc<LocalEngine>, spec: &str, after: u32) {
    use graft_core::{ImportHow, ImportModel};
    let Some((path, how)) = spec.rsplit_once(':') else {
        usage_error("--import takes FILE:HOW")
    };
    let how = match how {
        "copy" => ImportHow::Copy,
        "move" => ImportHow::Move,
        "link" => ImportHow::Link,
        other => usage_error(&format!("--import: {other:?} is not copy, move or link")),
    };
    let req = ImportModel {
        path: path.into(),
        kind: value("--import-kind"),
        folder: None,
        name: None,
        how,
        start: true,
        origin: Origin::Mcp {
            client: "demo-agent".into(),
        },
    };
    std::thread::spawn(move || {
        std::thread::sleep(graft_tokens::timing::DEV_FEED_INTERVAL * after);
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        match rt.block_on(engine.import_model(req)) {
            Ok(report) => println!("import {}", serde_json::json!(report)),
            Err(e) => println!("import refused: {e}"),
        }
    });
}

fn origin_of(spec: &str) -> Origin {
    match spec {
        "ui" => Origin::Ui,
        "cli" => Origin::Cli,
        s if s.starts_with("mcp:") => Origin::Mcp {
            client: s["mcp:".len()..].to_owned(),
        },
        other => usage_error(&format!("--origin {other:?} is not ui, cli or mcp:NAME")),
    }
}

fn start_engine() -> Arc<LocalEngine> {
    let cwd = std::env::current_dir().expect("cwd");
    let (mut config, _): (Config, _) =
        Config::load_from(&Layers::discover(&cwd)).expect("configuration");
    let root = root();
    config.plugin_dirs = [
        "python/plugins/graft-core-nodes",
        "python/plugins/graft-detect",
    ]
    .map(|p| root.join(p))
    .to_vec();
    LocalEngine::start(config, false).expect("engine start")
}

/// Validate every template (with model slots filled from the engine's registry) the way a run would.
fn check_templates(engine: &Arc<LocalEngine>) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    rt.block_on(engine.scan_models()).expect("model scan");
    let models = engine.models().list(&Default::default());
    for t in graft_ui::start::templates() {
        let graph = t.instantiate(&models);
        let diagnostics = rt
            .block_on(engine.validate(graft_core::GraphSource::graph(graph)))
            .expect("validate");
        println!("{}: {} diagnostics", t.title, diagnostics.0.len());
        for d in &diagnostics.0 {
            println!("  {:?} {} {}", d.severity, d.code, d.message);
        }
    }
}

fn main() {
    let window_size = parsed("--size", "WxH in logical px, such as 2000x1200", |s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });
    let no_engine = flag("--no-engine");
    let engine = (!no_engine).then(start_engine);
    let events = no_engine.then(|| feed(&value("--feed").unwrap_or_else(|| "log".into())));
    if let Some(engine) = &engine {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        let templates = graft_ui::start::templates();
        let models = engine.models();
        let opened: Option<GraphDoc> = if let Some(n) =
            parsed("--template", "a template number", |s| {
                s.parse::<usize>().ok()
            }) {
            let t = templates
                .get(n)
                .unwrap_or_else(|| usage_error(&format!("there is no template {n}")));
            let all = models.list(&Default::default());
            Some(t.instantiate(&all))
        } else {
            value("--graph").map(|path| {
                GraphDoc::load(
                    &std::fs::read_to_string(&path)
                        .unwrap_or_else(|e| usage_error(&format!("{path}: {e}"))),
                )
                .unwrap_or_else(|e| usage_error(&format!("{path}: {e}")))
            })
        };
        if let Some(graph) = opened {
            let doc = rt
                .block_on(engine.open_document(DocSource::Json { graph }))
                .expect("open the graph");
            engine
                .set_active_document(&doc)
                .expect("activate the graph");
        }
        if let Some(spec) = value("--import") {
            let after = parsed("--approval-after", "a count of feed intervals", |s| {
                s.parse::<u32>().ok()
            });
            import(engine.clone(), &spec, after.unwrap_or(10));
        }
        if let Some(kind) = value("--approval") {
            let (kind, origin) = (
                approval_kind(&kind),
                origin_of(&value("--origin").unwrap_or_else(|| "ui".into())),
            );
            let after = parsed("--approval-after", "a count of feed intervals", |s| {
                s.parse::<u32>().ok()
            })
            .unwrap_or(10);
            let engine = engine.clone();
            std::thread::spawn(move || {
                let rt = tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                    .expect("runtime");
                std::thread::sleep(graft_tokens::timing::DEV_FEED_INTERVAL * after);
                let req = ApprovalRequest {
                    id: "ap-1".into(),
                    kind,
                    summary: "Needed to run the open graph".into(),
                    details: serde_json::Value::Null,
                    origin,
                };
                let decision = rt.block_on(engine.request_approval(req));
                println!("approval-decision {decision:?}");
            });
        }
    }
    if flag("--check-templates") {
        check_templates(engine.as_ref().expect("--check-templates needs the engine"));
        return;
    }
    graft_ui::run_with(graft_ui::Launch {
        engine,
        start_screen: flag("--start"),
        dev: graft_ui::dev::Presets {
            events,
            data_dir: value("--data-dir").map(PathBuf::from),
            window_size,
            canvas: graft_ui::canvas::CanvasOptions {
                plugins: all_values("--plugins"),
                graph: value("--graph").map(PathBuf::from),
                ..Default::default()
            },
            at_launch: graft_ui::dev::AtLaunch {
                models_dialog: flag("--models"),
                model_picker: value("--picker"),
                ..Default::default()
            },
            assistant: None,
            assistant_card: None,
            assistant_demo: None,
        },
        ..Default::default()
    });
}

//! App-lane launcher until M3 wires the real binary: builds a `LocalEngine` from the layered config
//! (`LEAXER_DEV_CONFIG`, `LEAXER_DATA_DIR`, …) and opens the UI on it.
//!
//! `cargo run -p leaxer-ui --example dev_app`
//!
//! Options:
//! - `--no-engine`: the engine-less shell (until the engine facade lands).
//! - `--demo-events`: with `--no-engine`, feed the bridge a few synthetic engine events.
//! - `--demo-run`: with `--no-engine`, feed a synthetic run over `fixtures/a5-run.leaxer.json` (queued, cached, a stepping
//!   sampler with previews, a failure), to check the node looks without a worker.
//! - `--size WxH`: initial window size in logical px.
//! - `--data-dir PATH`: where the UI keeps its layout file.
//!
//! Canvas:
//! - `--fixture`: open the synthetic 1,200-node / 1,800-wire fixture (as a document with its own
//!   node manifest, edited through the core session like any graph).
//! - `--graph FILE`: open a graph document (`.leaxer.json`).
//! - `--manifest FILE` (repeatable): an extra node manifest for the catalog (development catalogs;
//!   manifests that share a plugin name are merged).
//! - `--plugins DIR` (repeatable): a plugin folder for the catalog and the engine.
//! - `--run`: queue the open graph once the window is up (an evidence run; Ctrl+Enter does the same).
//! - `--history`: show the history list from the start (also Ctrl+H on the canvas).
//! - `--zoom Z`, `--center NODE_ID|X,Y`: initial view (default: the document's saved view, else fit
//!   the whole graph).
//! - `--widgets rem|kit`: node-row controls: Leaxer's rem-only set (default) or gpui-kit's own.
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

use leaxer_core::EngineEvent;
use leaxer_engine::RunEvent;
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
    let Some(raw) = args.get(i + 1) else { usage_error(&format!("{name} needs a value: {expected}")) };
    match parse(raw) {
        Some(value) => Some(value),
        None => usage_error(&format!("{name} {raw:?} not understood: expected {expected}")),
    }
}

fn arg_value(name: &str) -> Option<String> {
    parsed_arg(name, "a value", |s| Some(s.to_owned()))
}

fn demo_feed() -> async_channel::Receiver<EngineEvent> {
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        let log = |level: &str, source: &str, message: &str| EngineEvent::Run {
            run: RunEvent::Log { level: level.into(), source: source.into(), message: message.into() },
        };
        let feed = [
            log("info", "engine", "demo feed started"),
            EngineEvent::ModelsChanged,
            EngineEvent::Run { run: RunEvent::WorkerState { env: "core".into(), state: "starting".into() } },
            log("warn", "models", "a checkpoint folder holds a file of an unsupported family"),
            EngineEvent::Run { run: RunEvent::WorkerState { env: "core".into(), state: "ready".into() } },
            log("error", "run", "example error line: out of memory while loading the model"),
        ];
        for event in feed {
            std::thread::sleep(leaxer_tokens::timing::DEV_FEED_INTERVAL);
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

/// A synthetic run over the nodes of `fixtures/a5-run.leaxer.json` (with `--no-engine`): queued, a node that finishes,
/// a cached one, the sampler stepping with previews, then a failing node. Lets the node looks be checked without a worker.
fn demo_run_feed() -> async_channel::Receiver<EngineEvent> {
    use leaxer_engine::{JobId, JobStatus, NodeRunState};
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        let job = JobId::fresh();
        let send = |run: RunEvent| tx.send_blocking(EngineEvent::Run { run }).is_ok();
        let state = |node: &str, state: NodeRunState| RunEvent::NodeState { job: job.clone(), node: node.into(), state };
        let wait = |ticks: u32| std::thread::sleep(leaxer_tokens::timing::DEV_FEED_INTERVAL / 2 * ticks);
        wait(20);
        eprintln!("demo run: feed started");
        send(RunEvent::JobQueued { job: job.clone() });
        send(RunEvent::JobStarted { job: job.clone() });
        for n in ["src", "srcsave", "pp", "save", "slp"] {
            send(state(n, NodeRunState::Queued));
        }
        wait(11);
        send(state("src", NodeRunState::Running { step: 0, total: 1, activity: "source".into() }));
        wait(4);
        send(state("src", NodeRunState::Done { ms: 312 }));
        send(state("srcsave", NodeRunState::Cached));
        let total = 200u32;
        send(state("pp", NodeRunState::Running { step: 0, total, activity: "sampling".into() }));
        for step in 1..=total {
            send(RunEvent::NodeProgress { job: job.clone(), node: "pp".into(), step, total, activity: "sampling".into(), message: None });
            if step % 6 == 0 {
                let side = 128u32;
                let rgb: Vec<u8> = (0..side * side)
                    .flat_map(|i| {
                        let (x, y) = ((i % side) as f32 / side as f32, (i / side) as f32 / side as f32);
                        let k = step as f32 / total as f32;
                        [((x * 255.0) * (1.0 - k) + 40.0 * k) as u8, ((y * 255.0) * k) as u8, (((x + y) * 127.0) * (0.4 + k)) as u8]
                    })
                    .collect();
                send(RunEvent::NodePreview { job: job.clone(), node: "pp".into(), step, width: side, height: side, rgb });
            }
            wait(1);
        }
        send(state("pp", NodeRunState::Done { ms: 14_000 }));
        wait(33);
        send(state("save", NodeRunState::Failed { message: "disk full while saving the image".into() }));
        send(RunEvent::JobFinished { job: job.clone(), status: JobStatus::Failed, outputs: Vec::new(), error: None });
        loop {
            std::thread::park();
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

fn canvas_options() -> leaxer_ui::canvas::CanvasOptions {
    let defaults = leaxer_ui::canvas::CanvasOptions::default();
    leaxer_ui::canvas::CanvasOptions {
        fixture: has_flag("--fixture"),
        graph: arg_value("--graph").map(PathBuf::from),
        manifests: all_values("--manifest"),
        plugins: all_values("--plugins"),
        history: has_flag("--history"),
        zoom: parsed_arg("--zoom", "a positive number such as 1.0", |z| z.parse::<f32>().ok().filter(|z| z.is_finite() && *z > 0.0)),
        center: arg_value("--center"),
        widgets: parsed_arg("--widgets", "rem or kit", leaxer_ui::canvas::WidgetSet::parse).unwrap_or(defaults.widgets),
        overlay: has_flag("--overlay"),
        auto_pan: has_flag("--auto-pan"),
        frame_log: has_flag("--frame-log"),
        probe: has_flag("--probe"),
        settings: None,
        wire_style: parsed_arg("--wire-style", "spline, angled or straight", leaxer_ui::canvas::WireStyle::parse),
    }
}

fn main() {
    let no_engine = has_flag("--no-engine");
    let engine = (!no_engine).then(|| {
        let cwd = std::env::current_dir().expect("working directory");
        let mut config = leaxer_core::Config::load(&cwd).expect("configuration");
        // `--plugins DIR` also reaches the engine, so a development plugin can run (not only be listed).
        for dir in all_values("--plugins") {
            if !config.plugin_dirs.contains(&dir) {
                config.plugin_dirs.push(dir);
            }
        }
        leaxer_core::LocalEngine::start(config, false).expect("engine start")
    });
    let window_size = parsed_arg("--size", "WxH in logical px, such as 2000x1200", |s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });
    let events = (no_engine && has_flag("--demo-events")).then(demo_feed).or_else(|| (no_engine && has_flag("--demo-run")).then(demo_run_feed));
    leaxer_ui::run_with(leaxer_ui::Launch {
        engine,
        events,
        data_dir: arg_value("--data-dir").map(PathBuf::from),
        window_size,
        canvas: canvas_options(),
        run_on_start: has_flag("--run"),
        ..Default::default()
    });
}

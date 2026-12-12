//! App-lane launcher until M3 wires the real binary: builds a `LocalEngine` from the layered config
//! (`LEAXER_DEV_CONFIG`, `LEAXER_DATA_DIR`, …) and opens the UI on it.
//!
//! `cargo run -p leaxer-ui --example dev_app`
//!
//! Options:
//! - `--no-engine`: the engine-less shell (until the engine facade lands).
//! - `--demo-events`: with `--no-engine`, feed the bridge a few synthetic engine events.
//! - `--size WxH`: initial window size in logical px.
//! - `--data-dir PATH`: where the UI keeps its layout file.
//!
//! Canvas:
//! - `--fixture`: open the synthetic 1,200-node / 1,800-wire fixture (as a document with its own
//!   node manifest, edited through the core session like any graph).
//! - `--graph FILE`: open a graph document (`.leaxer.json`).
//! - `--manifest FILE` (repeatable): an extra node manifest for the catalog (development catalogs;
//!   manifests that share a plugin name are merged).
//! - `--plugins DIR` (repeatable): a plugin folder for the catalog.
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
        let config = leaxer_core::Config::load(&cwd).expect("configuration");
        leaxer_core::LocalEngine::start(config, false).expect("engine start")
    });
    let window_size = parsed_arg("--size", "WxH in logical px, such as 2000x1200", |s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });
    let events = (no_engine && std::env::args().any(|a| a == "--demo-events")).then(demo_feed);
    leaxer_ui::run_with(leaxer_ui::Launch {
        engine,
        events,
        data_dir: arg_value("--data-dir").map(PathBuf::from),
        window_size,
        canvas: canvas_options(),
        ..Default::default()
    });
}

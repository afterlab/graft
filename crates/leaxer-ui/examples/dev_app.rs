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

use leaxer_core::EngineEvent;
use leaxer_engine::RunEvent;
use std::path::PathBuf;

fn arg_value(name: &str) -> Option<String> {
    let args: Vec<String> = std::env::args().collect();
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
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

fn main() {
    let no_engine = std::env::args().any(|a| a == "--no-engine");
    let engine = (!no_engine).then(|| {
        let cwd = std::env::current_dir().expect("working directory");
        let config = leaxer_core::Config::load(&cwd).expect("configuration");
        leaxer_core::LocalEngine::start(config, false).expect("engine start")
    });
    let window_size = arg_value("--size").and_then(|s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse().ok()?, h.parse().ok()?))
    });
    let events = (no_engine && std::env::args().any(|a| a == "--demo-events")).then(demo_feed);
    leaxer_ui::run_with(leaxer_ui::Launch {
        engine,
        events,
        data_dir: arg_value("--data-dir").map(PathBuf::from),
        window_size,
    });
}

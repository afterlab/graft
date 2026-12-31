//! Dev launcher for the output viewer: the outputs panel alone in a window, or the whole shell.
//!
//! `cargo run -p graft-ui --example viewer_app -- --outputs DIR`
//!
//! - `--outputs DIR`: the folder to list (output files and their `.graft-manifest.json` sidecars).
//! - `--file PATH`: open one more file (repeatable).
//! - `--drop PATH`: deliver a file as if dropped on the window; its embedded graph is restored.
//! - `--select-a N`, `--select-b N`: list positions (0 = newest) selected at start.
//! - `--mode view|side|wipe|diff|manifest|mask`, `--wipe F` (0..1): the first view.
//! - `--live FILE`: two seconds after start, report FILE as a finished job's output through the engine
//!   event stream (the path a real run takes into the list).
//! - `--shell`: open the whole shell (Outputs is in the right sidebar; Ctrl+3 shows it).
//! - `--size WxH`: initial window size in logical px.
//!
//! A flag value that cannot be read stops with a usage error (exit code 2).

use gpui_kit::*;
use graft_core::{EngineEvent, JobId, JobStatus, OutputKind, OutputRecord};
use graft_engine::RunEvent;
use graft_ui::viewer::{OutputsPanel, ViewMode, ViewerEvent, ViewerOptions, sidecar_of};
use graft_ui::{EngineBridge, actions, assets, theme};
use std::path::PathBuf;

fn usage_error(message: &str) -> ! {
    eprintln!("viewer_app: {message}");
    std::process::exit(2)
}

fn args() -> Vec<String> {
    std::env::args().skip(1).collect()
}

fn values(name: &str) -> Vec<String> {
    let args = args();
    let mut out = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == name {
            match args.get(i + 1) {
                Some(v) => out.push(v.clone()),
                None => usage_error(&format!("{name} needs a value")),
            }
        }
    }
    out
}

fn parsed<T>(name: &str, expected: &str, parse: impl Fn(&str) -> Option<T>) -> Option<T> {
    let raw = values(name).pop()?;
    match parse(&raw) {
        Some(v) => Some(v),
        None => usage_error(&format!(
            "{name} {raw:?} not understood: expected {expected}"
        )),
    }
}

/// A stream with one finished job that produced `file`, sent after a short delay.
fn live_feed(file: PathBuf) -> async_channel::Receiver<EngineEvent> {
    let (tx, rx) = async_channel::unbounded();
    std::thread::spawn(move || {
        std::thread::sleep(graft_tokens::timing::DEV_FEED_INTERVAL * 13);
        let bytes = std::fs::metadata(&file).map_or(0, |m| m.len());
        let record = OutputRecord {
            job: JobId("live-demo".into()),
            node: "n_save".into(),
            port: "images".into(),
            index: 0,
            manifest: sidecar_of(&file),
            mime: "image/png".into(),
            meta: serde_json::Value::Null,
            text: None,
            removed: false,
            bytes,
            width: None,
            height: None,
            duration_ms: None,
            kind: OutputKind::Saved,
            path: file,
        };
        let event = RunEvent::JobFinished {
            job: JobId("live-demo".into()),
            status: JobStatus::Succeeded,
            outputs: vec![record],
            error: None,
        };
        tx.send_blocking(EngineEvent::Run { run: event }).ok();
        loop {
            std::thread::park();
        }
    });
    rx
}

struct Standalone {
    panel: Entity<OutputsPanel>,
}

impl Render for Standalone {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        div().size_full().child(self.panel.clone())
    }
}

fn main() {
    graft_ui::viewer::configure(ViewerOptions {
        outputs_dir: values("--outputs").pop().map(PathBuf::from),
        files: values("--file").into_iter().map(PathBuf::from).collect(),
        drops: values("--drop").into_iter().map(PathBuf::from).collect(),
        select_a: parsed("--select-a", "a list position", |s| s.parse().ok()),
        select_b: parsed("--select-b", "a list position", |s| s.parse().ok()),
        mode: parsed(
            "--mode",
            "view, side, wipe, diff, manifest or mask",
            ViewMode::parse,
        ),
        wipe: parsed("--wipe", "a number from 0 to 1", |s| {
            s.parse::<f32>().ok().filter(|w| (0.0..=1.0).contains(w))
        }),
    });
    let size = parsed("--size", "WxH in logical px, such as 2000x1200", |s| {
        let (w, h) = s.split_once('x')?;
        Some((w.parse::<f32>().ok()?, h.parse::<f32>().ok()?))
    });
    if args().iter().any(|a| a == "--shell") {
        graft_ui::run_with(graft_ui::Launch {
            dev: graft_ui::dev::Presets {
                window_size: size,
                data_dir: values("--data-dir").pop().map(PathBuf::from),
                ..Default::default()
            },
            ..Default::default()
        });
        return;
    }
    gpui_kit::application()
        .with_assets(assets::AppAssets)
        .run(move |cx: &mut App| {
            if let Err(e) = assets::register_fonts(cx) {
                eprintln!("viewer_app: fonts: {e}");
            }
            gpui_kit::init(cx);
            theme::apply(cx);
            actions::install(cx);
            graft_ui::viewer::install_keys(cx);
            let (width, height) = size.unwrap_or((2000.0, 1200.0));
            let bounds = Bounds::centered(None, gpui_kit::size(px(width), px(height)), cx);
            let options = WindowOptions {
                window_bounds: Some(WindowBounds::Windowed(bounds)),
                ..Default::default()
            };
            gpui_kit::open_window(options, cx, |_, cx| {
                let events = values("--live").pop().map(|f| live_feed(PathBuf::from(f)));
                let bridge = cx.new(|cx| EngineBridge::new(None, events, cx));
                let panel = cx.new(|cx| OutputsPanel::new(bridge, cx));
                cx.subscribe(&panel, |_, event: &ViewerEvent, _| {
                    println!("viewer-event {event:?}")
                })
                .detach();
                cx.new(|_| Standalone { panel })
            })
            .detach_and_log_err(cx);
        });
}

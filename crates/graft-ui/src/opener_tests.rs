//! A double click opens a result with the system's app wherever a result shows: the viewer of every kind of file, in a
//! node and in Outputs, and the Queue. (The thumbnails and the pixel viewer: `viewer/panel/tests.rs`.)

use gpui_kit::component::Root;
use gpui_kit::{
    AppContext as _, MouseButton, MouseDownEvent, MouseUpEvent, Pixels, Point, TestAppContext,
    VisualTestContext, px, size,
};
use graft_core::EngineEvent;
use graft_engine::{JobId, JobStatus, RunEvent};
use std::path::PathBuf;

use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView};
use crate::media::{MediaSource, NodeMedia};
use crate::opener;
use crate::runs::QueuePanel;
use crate::viewer::OutputsPanel;

fn start(cx: &mut TestAppContext) {
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    opener::launched();
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-open-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    graft_types::fs_util::canonicalize(&dir).unwrap()
}

fn settle(cx: &mut VisualTestContext) {
    for _ in 0..3 {
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
    }
}

fn press(at: Point<Pixels>, click_count: usize, cx: &mut VisualTestContext) {
    let button = MouseButton::Left;
    cx.simulate_event(MouseDownEvent {
        position: at,
        click_count,
        button,
        ..Default::default()
    });
    cx.simulate_event(MouseUpEvent {
        position: at,
        click_count,
        button,
        ..Default::default()
    });
    settle(cx);
}

#[gpui_kit::test]
fn a_double_click_on_any_viewer_opens_its_file(cx: &mut TestAppContext) {
    start(cx);
    let dir = folder("viewers");
    let material = crate::media::material::load::tests::material(&dir.join("brick"), "opengl", &[]);
    let kinds = [
        ("clip.mp4", "video-frame"),
        ("tone.wav", "audio-wave"),
        ("cup.glb", "mesh-picture"),
        ("scan.spz", "splat-picture"),
        ("mark.svg", "svg-picture"),
        ("photo.jpg", "still-body"),
        ("note.txt", "still-body"),
        ("data.json", "still-body"),
        ("brick/material.json", "material-picture"),
    ];
    for (name, picture) in kinds {
        let path = dir.join(name);
        // What a double click opens: the file, or a material's folder.
        let mut opens = path.clone();
        let mut source = MediaSource::from_path(&path);
        match name {
            "brick/material.json" => opens = material.parent().unwrap().to_path_buf(),
            // No header to tell it by: the record's mime says it is a splat.
            "scan.spz" => {
                std::fs::write(&path, b"x").unwrap();
                source = MediaSource::new(path, crate::media::splat::MIME, serde_json::Value::Null);
            }
            _ => std::fs::write(&path, b"x").unwrap(),
        }
        for dock in [false, true] {
            let (_, cx) = cx.add_window_view(|_, cx| {
                let mut host = if dock {
                    NodeMedia::dock()
                } else {
                    NodeMedia::node()
                };
                host.set_sources(vec![source.clone()], cx);
                if dock {
                    host.fit_dock(400.0, 500.0, cx);
                }
                host
            });
            cx.simulate_resize(size(px(500.0), px(600.0)));
            settle(cx);
            let at = cx
                .debug_bounds(picture)
                .unwrap_or_else(|| panic!("{name}: no {picture}"))
                .center();
            press(at, 1, cx);
            assert!(
                opener::launched().is_empty(),
                "{name}, dock {dock}: one click"
            );
            press(at, 2, cx);
            assert_eq!(opener::launched(), [opens.clone()], "{name}, dock {dock}");
            press(at, 3, cx);
            assert!(
                opener::launched().is_empty(),
                "{name}, dock {dock}: a third click"
            );
            // The same file opens again in the next round.
            cx.update(|_, cx| opener::forget(cx));
        }
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[gpui_kit::test]
fn a_result_in_the_queue_opens_on_a_double_click(cx: &mut TestAppContext) {
    start(cx);
    let dir = folder("queue");
    let file = dir.join("a.png");
    image::RgbImage::new(16, 16).save(&file).unwrap();
    let (send, events) = async_channel::unbounded();
    let (_, cx) = cx.add_window_view(|window, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(events), cx));
        let canvas = cx.new(|cx| CanvasView::with_engine(CanvasOptions::default(), None, cx));
        let outputs = cx.new(|cx| OutputsPanel::new(bridge.clone(), cx));
        let panel = cx.new(|cx| QueuePanel::new(bridge, canvas, outputs, cx));
        Root::new(panel, window, cx)
    });
    cx.simulate_resize(size(px(1200.0), px(600.0)));
    let job = JobId("j1".into());
    let record = serde_json::from_value(serde_json::json!({
        "job": "j1", "node": "n_1", "port": "image", "index": 0, "kind": "saved", "path": file, "mime": "image/png",
        "bytes": 100, "width": 16, "height": 16, "duration_ms": null, "manifest": dir.join("none")
    }))
    .unwrap();
    for run in [
        RunEvent::JobQueued {
            job: job.clone(),
            batch: None,
        },
        RunEvent::JobStarted { job: job.clone() },
        RunEvent::JobFinished {
            job,
            status: JobStatus::Succeeded,
            outputs: vec![record],
            error: None,
        },
    ] {
        send.try_send(EngineEvent::Run { run }).unwrap();
        settle(cx);
    }
    let at = cx
        .debug_bounds("result-0")
        .expect("the result shows")
        .center();
    press(at, 1, cx);
    assert!(opener::launched().is_empty());
    press(at, 2, cx);
    assert_eq!(opener::launched(), [file]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A preview opened in another app is a file Graft would delete: it stays while Graft runs, also when the data folder is
/// reached through a link.
#[gpui_kit::test]
fn a_preview_open_in_another_app_survives_the_clean_up(cx: &mut TestAppContext) {
    use graft_core::{Config, EngineApi as _, GraphSource, LocalEngine, RunRequest, StoragePart};
    start(cx);
    cx.executor().allow_parking();
    let dir = folder("held");
    #[allow(unused_mut)]
    let mut data = dir.join("data");
    std::fs::create_dir_all(&data).unwrap();
    #[cfg(unix)]
    {
        let link = dir.join("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&data, &link).unwrap();
        data = link;
    }
    let config = Config {
        data_dir: data,
        outputs_dir: dir.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).unwrap();
    let own = engine.clone();
    let (_, cx) = cx.add_window_view(|_, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(Some(own), None, cx));
        crate::panels::PanelSet::new(&bridge, CanvasOptions::default(), cx);
        gpui_kit::Empty
    });
    let run = |text: &str| {
        let graph = serde_json::json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-0000000000ab",
            "nodes": {"n_show": {"type": "graft.std@1.0/PreviewText", "inputs": {"text": {"value": text}}}}});
        let request = RunRequest {
            source: GraphSource::graph(serde_json::from_value(graph).unwrap()),
            inputs: Default::default(),
            set: Vec::new(),
            targets: Default::default(),
            count: 1,
            priority: 0,
            approvals: Vec::new(),
            cache: Default::default(),
            hold: Default::default(),
            values: Default::default(),
            origin: graft_core::graph::Origin::Cli,
        };
        let job = engine.handle().block_on(engine.run(request)).unwrap()[0].clone();
        loop {
            let now = engine.job_snapshot(&job).expect("the engine queued it");
            if now.status == JobStatus::Succeeded {
                return now.outputs[0].path.clone();
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    let (opened, other) = (run("one"), run("two"));
    cx.update(|_, cx| opener::open(&opened, cx));
    engine
        .handle()
        .block_on(engine.clear_storage_part(StoragePart::Temp));
    assert!(!other.exists(), "nothing shows it");
    assert!(opened.exists(), "another app shows it");
    drop(engine);
    std::fs::remove_dir_all(&dir).ok();
}

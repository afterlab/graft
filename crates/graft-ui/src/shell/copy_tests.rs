//! What an agent does with workflows beside each other (`open_graph copy` and `path`, `close_document`) in the window's tabs.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext};
use graft_core::{Config, DocSource, EngineApi, LocalEngine};
use graft_graph::GraphDoc;
use std::sync::Arc;
use std::time::Duration;

use super::Shell;
use super::layout_tests::Dir;
use crate::bridge::EngineBridge;
use crate::canvas::{CanvasOptions, CanvasView};
use crate::layout_store::LayoutStore;

fn window<'a>(
    dir: &Dir,
    cx: &'a mut TestAppContext,
) -> (
    Arc<LocalEngine>,
    Entity<CanvasView>,
    &'a mut VisualTestContext,
) {
    std::fs::write(dir.0.join("network.toml"), "offline = true\n").expect("settings");
    let config = Config {
        data_dir: dir.0.clone(),
        network_file: Some(dir.0.join("network.toml")),
        outputs_dir: dir.0.join("out"),
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, true).expect("an engine");
    cx.executor().allow_parking();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let (mut shell, own) = (None, engine.clone());
    let (_, cx) = cx.add_window_view(|window, cx| {
        let (_, events) = async_channel::unbounded();
        let bridge = cx.new(|cx| EngineBridge::new(Some(own), Some(events), cx));
        let store = LayoutStore::in_data_dir(&dir.0);
        let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    let canvas = shell
        .expect("a shell")
        .read_with(cx, |s, _| s.panels.graph().clone());
    (engine, canvas, cx)
}

/// The answer of a call that the window takes part in.
fn answer<T: Send + 'static>(
    cx: &mut VisualTestContext,
    asked: impl Future<Output = T> + Send + 'static,
) -> T {
    let asked = crate::rt::spawn(asked);
    for _ in 0..1000 {
        cx.run_until_parked();
        if let Ok(answer) = asked.try_recv() {
            return answer;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("no answer")
}

fn titles(canvas: &Entity<CanvasView>, cx: &mut VisualTestContext) -> Vec<String> {
    canvas.read_with(cx, |c, _| {
        c.workflows().into_iter().map(|w| w.title).collect()
    })
}

#[gpui_kit::test]
fn an_agents_copy_stands_beside_its_original(cx: &mut TestAppContext) {
    let dir = Dir::new("agent-copy");
    let (engine, canvas, cx) = window(&dir, cx);
    for name in ["poster", "film"] {
        let path = dir.0.join(format!("{name}.graft"));
        std::fs::write(&path, GraphDoc::new(name).to_json_pretty()).expect("a file");
        canvas.update(cx, |c, cx| assert!(c.open_workflow_path(path, cx)));
    }
    cx.run_until_parked();
    let doc = canvas
        .read_with(cx, |c, _| {
            c.workflows()
                .into_iter()
                .find(|w| w.title == "poster")
                .and_then(|w| w.doc)
        })
        .expect("its document");
    let own = engine.clone();
    let copy = answer(cx, async move { own.copy_document(doc).await }).expect("a copy");
    // What the bridge does with the event.
    canvas.update(cx, |c, cx| {
        c.on_engine_event(
            &graft_core::EngineEvent::DocOpened { doc: copy.clone() },
            cx,
        )
    });
    assert_eq!(titles(&canvas, cx), ["poster", "poster copy", "film"]);
    let (dirty, on_screen) = canvas.read_with(cx, |c, _| {
        let copy = c
            .workflows()
            .into_iter()
            .find(|w| w.title == "poster copy")
            .expect("the copy");
        (copy.dirty, copy.active)
    });
    assert!(dirty && on_screen, "it is in no file yet, and on screen");
    // Closed by the agent, its tab goes and its work stays.
    let own = engine.clone();
    let closed = copy.clone();
    assert!(
        answer(cx, async move { own.put_away(closed).await })
            .expect("closed")
            .kept
    );
    canvas.update(cx, |c, cx| {
        c.on_engine_event(
            &graft_core::EngineEvent::DocClosed { doc: copy.clone() },
            cx,
        )
    });
    cx.run_until_parked();
    assert_eq!(titles(&canvas, cx), ["poster", "film"]);
    assert!(
        engine.list_recovery().iter().any(|r| r.id == copy.0),
        "the tab that goes does not take it along"
    );
}

#[gpui_kit::test]
fn an_agent_opens_a_workflow_of_comfyui(cx: &mut TestAppContext) {
    let dir = Dir::new("agent-comfy");
    let (engine, canvas, cx) = window(&dir, cx);
    let path = dir.0.join("theirs.json");
    std::fs::write(&path, include_str!("../import/comfy_samples/sdxl-ui.json")).expect("a file");
    let (own, file) = (engine.clone(), path.clone());
    let opened = answer(cx, async move { own.open_workflow(file).await }).expect("opened");
    canvas.update(cx, |c, cx| {
        c.on_engine_event(
            &graft_core::EngineEvent::DocOpened {
                doc: opened.doc.clone(),
            },
            cx,
        )
    });
    let graph = engine
        .with_session(&opened.doc, |s| s.snapshot())
        .expect("its graph");
    assert!(!graph.nodes.is_empty());
    let tab = canvas
        .read_with(cx, |c, _| {
            c.workflows()
                .into_iter()
                .find(|w| w.doc.as_ref() == Some(&opened.doc))
        })
        .expect("its tab");
    assert!(tab.dirty, "it is in no file of Graft yet");
    // A picture made with ComfyUI has its workflow in it.
    let picture = dir.0.join("made there.png");
    let mut png = png::Encoder::new(std::fs::File::create(&picture).expect("a file"), 1, 1);
    png.set_color(png::ColorType::Rgb);
    png.add_text_chunk(
        "workflow".into(),
        include_str!("../import/comfy_samples/sdxl-ui.json").into(),
    )
    .expect("its text");
    png.write_header()
        .and_then(|mut w| w.write_image_data(&[1, 2, 3]))
        .expect("a picture");
    let own = engine.clone();
    let made = answer(cx, async move { own.open_workflow(picture).await }).expect("opened");
    let nodes = |doc| engine.with_session(doc, |s| s.snapshot().nodes.len());
    assert_eq!(nodes(&made.doc), nodes(&opened.doc));
    // A file nobody knows is refused as before.
    let other = dir.0.join("other.json");
    std::fs::write(&other, "{\"a\": 1}").expect("a file");
    let own = engine.clone();
    let why = answer(cx, async move { own.open_workflow(other).await })
        .expect_err("no workflow")
        .to_string();
    assert!(!why.contains("ComfyUI"), "{why}");
    let own = engine.clone();
    assert!(
        answer(cx, async move {
            own.open_document(DocSource::Path { path }).await
        })
        .is_err(),
        "the old call is as it was"
    );
}

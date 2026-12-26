//! An agent's rename of a workflow's file (`tidy_workflow`) goes through the tab that holds it, as the tab's Rename.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, TestAppContext};
use graft_core::{Config, EngineApi, LocalEngine};
use graft_graph::GraphDoc;
use std::time::Duration;

use super::Shell;
use super::layout_tests::Dir;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::LayoutStore;

#[gpui_kit::test]
fn an_agents_rename_goes_through_the_tab(cx: &mut TestAppContext) {
    let dir = Dir::new("agent-rename");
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
    let shell = shell.expect("a shell");
    let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
    let path = dir.0.join("poster.graft");
    std::fs::write(&path, GraphDoc::new("poster").to_json_pretty()).expect("a file");
    let opened = path.clone();
    canvas.update(cx, |c, cx| assert!(c.open_workflow_path(opened, cx)));
    cx.run_until_parked();
    let tab = |cx: &mut gpui_kit::VisualTestContext, title: &str| {
        canvas.read_with(cx, |c, _| {
            c.workflows().into_iter().find(|w| w.title == title)
        })
    };
    let doc = tab(cx, "poster")
        .and_then(|w| w.doc)
        .expect("the tab's document");
    let asked =
        crate::rt::spawn(async move { engine.rename_document(doc, "Poster final".into()).await });
    let mut done = None;
    for _ in 0..400 {
        cx.run_until_parked();
        if let Ok(answer) = asked.try_recv() {
            done = Some(answer);
            break;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let new = done.expect("an answer").expect("renamed");
    assert_eq!(new.file_name().unwrap(), "Poster final.graft");
    assert!(new.is_file() && !path.exists());
    let renamed = tab(cx, "Poster final").expect("the tab has the file's new name");
    assert!(!renamed.dirty, "nothing was edited");
    // As the tab's own Rename: the recent list follows the file (the engine alone would not know of it).
    let recent: Vec<std::path::PathBuf> = shell.read_with(cx, |s, cx| {
        s.start
            .read(cx)
            .recent()
            .iter()
            .map(|r| r.path.clone())
            .collect()
    });
    assert!(
        recent.iter().any(|p| p.ends_with("Poster final.graft")),
        "{recent:?}"
    );
    assert!(
        !recent.iter().any(|p| p.ends_with("poster.graft")),
        "{recent:?}"
    );
}

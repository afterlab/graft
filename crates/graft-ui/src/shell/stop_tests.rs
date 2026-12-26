//! Stop on a run that waits for the Python setup question ends it at once, and the screen that asked goes with it.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, TestAppContext, VisualTestContext};
use graft_core::{Config, EngineApi as _, LocalEngine};
use serde_json::json;
use std::time::Duration;

use super::Shell;
use super::layout_tests::Dir;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::LayoutStore;

#[gpui_kit::test]
fn stop_ends_a_run_that_waits_for_the_setup_question(cx: &mut TestAppContext) {
    let dir = Dir::new("stop-waiting");
    let plugin = dir.0.join("packs/acme.wait");
    std::fs::create_dir_all(&plugin).unwrap();
    let manifest = json!({"manifest_version": 1, "name": "acme.wait", "version": "0.1.0", "title": "Wait",
        "license": "", "sdk": ">=0.1, <0.2", "manifest_hash": "",
        "environment": {"kind": "python", "python": "3.13", "group": "wait"},
        "nodes": [{"id": "Say", "version": "1.0", "title": "Say", "category": "test", "output_node": true,
            "inputs": [{"name": "text", "ty": "String", "default": "hi"}], "outputs": [],
            "implementations": [{"worker": "python", "entry": "acme.nodes:say"}]}]});
    std::fs::write(plugin.join("graft-plugin.json"), manifest.to_string()).unwrap();
    std::fs::write(plugin.join("pyproject.toml"), "[project]\nname = \"x\"\n").unwrap();
    std::fs::write(plugin.join("uv.lock"), "version = 1\n").unwrap();
    std::fs::write(dir.0.join("network.toml"), "offline = true\n").expect("settings");
    let config = Config {
        data_dir: dir.0.clone(),
        network_file: Some(dir.0.join("network.toml")),
        outputs_dir: dir.0.join("out"),
        plugin_dirs: vec![dir.0.join("packs")],
        ..Config::defaults()
    };
    let engine = LocalEngine::start(config, false).expect("an engine");
    cx.executor().allow_parking();
    cx.update(|cx| {
        gpui_kit::init(cx);
        crate::theme::apply(cx);
        crate::actions::install(cx);
        crate::mounts::install(cx);
    });
    let (mut shell, own) = (None, engine.clone());
    let (_, cx) = cx.add_window_view(|window, cx| {
        let events = own.subscribe();
        let bridge = cx.new(|cx| EngineBridge::new(Some(own), Some(events), cx));
        let store = LayoutStore::in_data_dir(&dir.0);
        let view = cx.new(|cx| Shell::new(bridge, store, CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    let shell = shell.expect("a shell");
    let setup = shell.read_with(cx, |s, _| s.setup.clone());
    setup.update(cx, |s, cx| s.close(cx));
    let path = dir.0.join("wait.graft");
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-000000000009",
        "nodes": {"n": {"type": "acme.wait@1.0/Say", "inputs": {}}}});
    std::fs::write(&path, graph.to_string()).expect("a file");
    shell.update(cx, |s, cx| {
        s.graph_do(cx, |c, cx| {
            c.open_workflow_path(path, cx);
        })
    });
    cx.run_until_parked();
    let wait =
        |cx: &mut VisualTestContext, what: &str, ok: &dyn Fn(&mut VisualTestContext) -> bool| {
            for _ in 0..2000 {
                cx.run_until_parked();
                cx.executor().advance_clock(Duration::from_millis(100));
                if ok(cx) {
                    return;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            panic!(
                "{what}: live {} stoppable {} open {} pending {}",
                shell.read_with(cx, |s, cx| s.live_jobs(cx)),
                shell.read_with(cx, |s, cx| s.stoppable(cx)),
                setup.read_with(cx, |s, _| s.is_open()),
                engine.pending_approvals().len()
            );
        };
    shell.update(cx, |s, cx| s.run_graph(cx));
    wait(cx, "the setup question opens the screen", &|cx| {
        setup.read_with(cx, |s, _| s.is_open())
    });
    assert_eq!(shell.read_with(cx, |s, cx| s.live_jobs(cx)), 1);

    shell.update(cx, |s, cx| s.cancel_run(cx));
    wait(cx, "the run ends and the screen closes", &|cx| {
        shell.read_with(cx, |s, cx| s.live_jobs(cx) == 0 && !s.stoppable(cx))
            && !setup.read_with(cx, |s, _| s.is_open())
    });
    assert!(engine.pending_approvals().is_empty());
}

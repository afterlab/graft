//! A workflow whose plugin can only come out of its bundle, through the real window: Install asks once more, above the
//! prompt, and starts on the safe answer.

use gpui_kit::component::Root;
use gpui_kit::{AppContext as _, KeyUpEvent, Keystroke, TestAppContext, VisualTestContext};
use graft_core::{ApprovalDecision, Config, EngineApi as _, LocalEngine};
use serde_json::json;
use std::time::Duration;

use super::Shell;
use super::layout_tests::Dir;
use crate::bridge::EngineBridge;
use crate::canvas::CanvasOptions;
use crate::layout_store::LayoutStore;

const COMMIT: &str = "1212121212121212121212121212121212121212";
const MANIFEST: &str = r#"{"manifest_version":1,"name":"known.plugin","version":"1.0.0","title":"Known","license":"","sdk":">=0.1, <0.2","requires":{},"nodes":[],"manifest_hash":""}"#;
/// The content hash of the two files of the plugin below.
const HASH: &str = "sha256:a0767429972a8b0719f9260d3f23da38c93a441b30d473b8d573cd2f16cb7734";

#[gpui_kit::test]
fn install_asks_above_the_prompt_before_it_takes_code_out_of_a_bundle(cx: &mut TestAppContext) {
    let dir = Dir::new("bundle-code");
    let bundle = dir.0.join("nice");
    // Nothing listens there: the repository cannot be reached.
    let code = bundle
        .join("plugins/127.0.0.1_9/known")
        .join(format!("plugin@{COMMIT}"));
    std::fs::create_dir_all(&code).unwrap();
    std::fs::write(code.join("graft-plugin.json"), MANIFEST).unwrap();
    std::fs::write(code.join("nodes.py"), "x = 1\n").unwrap();
    let graph = json!({"format": "graft.graph", "version": 1, "id": "0193c6a8-0000-7000-8000-000000000011", "nodes": {},
        "requires": {"plugins": {"known.plugin": {"source": "127.0.0.1:9/known/plugin", "version": "v1.0.0",
            "commit": COMMIT, "hash": HASH}}}});
    let path = bundle.join("workflow.graft");
    std::fs::write(&path, graph.to_string()).unwrap();
    std::fs::write(dir.0.join("network.toml"), "offline = true\n").unwrap();
    let config = Config {
        data_dir: dir.0.join("data"),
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
    shell.update(cx, |s, cx| {
        s.start_open = false;
        s.graph_do(cx, |c, cx| {
            c.open_workflow_path(path, cx);
        })
    });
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
            panic!("{what}");
        };
    let asked = |cx: &mut VisualTestContext| {
        shell.read_with(cx, |s, cx| s.approvals().read(cx).waiting() == 1)
            && cx.debug_bounds("approval-risk").is_some()
    };
    let installed = || {
        let infos = engine.plugin_infos();
        infos.iter().any(|p| p.name == "known.plugin" && p.active)
    };
    wait(cx, "the prompt for the missing plugin", &|cx| {
        shell.read_with(cx, |s, _| s.plugin_prompt.is_some())
    });
    let install = |cx: &mut VisualTestContext| {
        let prompt = shell.read_with(cx, |s, _| s.plugin_prompt.clone().expect("the prompt"));
        prompt.update(cx, |p, cx| p.install(cx));
    };

    install(cx);
    wait(cx, "the question about the bundle", &asked);
    // Enter presses the button that has the keyboard: the one that refuses.
    cx.simulate_keystrokes("enter");
    let keystroke = Keystroke::parse("enter").unwrap();
    cx.simulate_event(KeyUpEvent { keystroke });
    wait(cx, "the answer", &|_| engine.pending_approvals().is_empty());
    assert!(!installed());

    wait(cx, "the prompt is there again", &|cx| {
        install(cx);
        asked(cx)
    });
    let question = engine.pending_approvals().remove(0);
    assert!(
        question.summary.contains("comes from the bundle nice"),
        "{}",
        question.summary
    );
    engine.resolve_approval(&question.id, ApprovalDecision::Approved { remember: false });
    wait(cx, "installed, and the prompt goes", &|cx| {
        installed() && shell.read_with(cx, |s, _| s.plugin_prompt.is_none())
    });
}

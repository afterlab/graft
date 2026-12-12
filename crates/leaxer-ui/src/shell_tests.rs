//! Escape closes every overlay: the approval dialog, the start screen, the Models dialog and the
//! loader picker. The nested-compositor harness cannot deliver the key, so these tests send the
//! key (and the `CloseOverlay` action) through the real keymap, focus and key handlers of a Shell
//! in a headless test window.

use super::{CanvasOptions, EngineBridge, LayoutStore, Shell};
use crate::{actions, theme};
use gpui_kit::base::Root;
use gpui_kit::{AppContext, Context, Entity, TestAppContext, Window, WindowHandle, point, px, size};
use gpui_kit::test::TestWindowExt;
use leaxer_core::{ApprovalKind, ApprovalRequest, EngineEvent};
use leaxer_graph::Origin;

struct Fixture {
    window: WindowHandle<Root>,
    shell: Entity<Shell>,
    events: async_channel::Sender<EngineEvent>,
}

fn open(cx: &mut TestAppContext) -> Fixture {
    cx.update(|cx| {
        gpui_kit::init(cx);
        theme::apply(cx);
        actions::install(cx);
    });
    let dir = std::env::temp_dir().join(format!("leaxer-ui-shell-test-{}", std::process::id()));
    let (events, rx) = async_channel::unbounded();
    let mut shell = None;
    let window = cx.open_window(size(px(1600.0), px(1000.0)), |window, cx| {
        let bridge = cx.new(|cx| EngineBridge::new(None, Some(rx), cx));
        let view = cx.new(|cx| Shell::new(bridge, LayoutStore::in_data_dir(&dir), CanvasOptions::default(), window, cx));
        shell = Some(view.clone());
        Root::new(view, window, cx)
    });
    let shell = shell.expect("the window ran its builder");
    cx.update_window(window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    Fixture { window, shell, events }
}

fn press_escape(cx: &mut TestAppContext, f: &Fixture) {
    cx.update_window(f.window.into(), |_, window, cx| window.press("escape", cx)).expect("window");
}

fn with_shell<R>(cx: &mut TestAppContext, f: &Fixture, run: impl FnOnce(&mut Shell, &mut Window, &mut Context<Shell>) -> R) -> R {
    cx.update_window(f.window.into(), |_, window, cx| f.shell.update(cx, |shell, cx| run(shell, window, cx))).expect("window")
}

#[gpui_kit::test]
fn escape_closes_the_models_dialog(cx: &mut TestAppContext) {
    let f = open(cx);
    with_shell(cx, &f, |shell, window, cx| shell.show_models(true, window, cx));
    cx.update_window(f.window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    assert!(f.shell.read_with(cx, |s, _| s.models_open));
    press_escape(cx, &f);
    assert!(!f.shell.read_with(cx, |s, _| s.models_open), "Escape closes the Models dialog");
}

#[gpui_kit::test]
fn the_close_overlay_action_closes_the_picker_then_the_dialog(cx: &mut TestAppContext) {
    let f = open(cx);
    with_shell(cx, &f, |shell, window, cx| {
        shell.show_models(true, window, cx);
        shell.show_model_picker("checkpoint", None, point(px(400.0), px(200.0)), window, cx);
    });
    cx.update_window(f.window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    let dispatch = |cx: &mut TestAppContext| {
        cx.update_window(f.window.into(), |_, window, cx| window.dispatch_action(Box::new(actions::CloseOverlay), cx)).expect("window");
    };
    dispatch(cx);
    assert!(f.shell.read_with(cx, |s, _| s.picker.is_none() && s.models_open), "the picker closes first");
    dispatch(cx);
    assert!(!f.shell.read_with(cx, |s, _| s.models_open), "then the Models dialog");
}

#[gpui_kit::test]
fn escape_closes_the_loader_picker(cx: &mut TestAppContext) {
    let f = open(cx);
    with_shell(cx, &f, |shell, window, cx| shell.show_model_picker("checkpoint", None, point(px(400.0), px(200.0)), window, cx));
    cx.update_window(f.window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    assert!(f.shell.read_with(cx, |s, _| s.picker.is_some()));
    press_escape(cx, &f);
    assert!(f.shell.read_with(cx, |s, _| s.picker.is_none()), "Escape closes the picker");
}

#[gpui_kit::test]
fn escape_closes_the_start_screen(cx: &mut TestAppContext) {
    let f = open(cx);
    with_shell(cx, &f, |shell, window, cx| shell.show_start_first(window, cx));
    cx.update_window(f.window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    assert!(f.shell.read_with(cx, |s, _| s.start_open));
    press_escape(cx, &f);
    assert!(!f.shell.read_with(cx, |s, _| s.start_open), "Escape dismisses the start screen");
}

#[gpui_kit::test]
fn escape_denies_and_closes_the_approval_dialog(cx: &mut TestAppContext) {
    let f = open(cx);
    let req = ApprovalRequest {
        id: "ap-test".into(),
        kind: ApprovalKind::SyncEnvironment { env: "core".into() },
        summary: "Set up an environment".into(),
        details: serde_json::Value::Null,
        origin: Origin::Ui,
    };
    f.events.send_blocking(EngineEvent::ApprovalRequested { req }).expect("channel");
    cx.run_until_parked();
    // The dialog takes focus on a deferred turn after it first renders.
    cx.update_window(f.window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    cx.run_until_parked();
    cx.update_window(f.window.into(), |_, window, cx| window.render_frame(cx)).expect("window");
    let approvals = f.shell.read_with(cx, |s, _| s.approvals.clone());
    assert_eq!(approvals.read_with(cx, |a, _| a.waiting()), 1);
    press_escape(cx, &f);
    assert_eq!(approvals.read_with(cx, |a, _| a.waiting()), 0, "Escape answers the request");
    let denied = approvals.read_with(cx, |a, _| matches!(a.answers.last(), Some((_, leaxer_core::ApprovalDecision::Denied { .. }))));
    assert!(denied, "and the answer is Deny");
}

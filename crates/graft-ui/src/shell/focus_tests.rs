//! The keyboard after the graph on screen changed: with the cursor left in a field of a card that is gone,
//! the shortcuts work without a click on the canvas first.

use gpui_kit::{Entity, Focusable as _, TestAppContext, VisualTestContext, px, size};
use graft_graph::{GraphDoc, Scope};
use graft_types::SubgraphId;
use serde_json::json;

use super::Shell;
use super::layout_tests::{Dir, open, regions};
use crate::actions;

/// A workflow with one text node, and one like it inside a subgraph.
fn doc(id: &str) -> GraphDoc {
    let text = json!({"type": "graft.std@1.0/String", "inputs": {"value": {"value": "a"}}});
    serde_json::from_value(json!({"format": "graft.graph", "version": 1, "id": id,
        "nodes": {"n_text": text, "n_call": {"type": "@sub/sg_one", "inputs": {}}},
        "subgraphs": {"sg_one": {"title": "One", "inputs": [], "outputs": [], "nodes": {"n_text": text}}},
        "layout": {"root": {"nodes": {"n_text": {"pos": [0, 0]}, "n_call": {"pos": [400, 0]}}}, "sg_one": {"nodes": {"n_text": {"pos": [0, 0]}}}},
    })).expect("a document")
}

fn type_in_a_field(shell: &Entity<Shell>, cx: &mut VisualTestContext) {
    let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
    canvas.update(cx, |_, cx| cx.notify());
    cx.run_until_parked();
    assert!(
        canvas.update_in(cx, |v, window, cx| v.focus_a_field(window, cx)),
        "a card with a field is on screen"
    );
    cx.run_until_parked();
    let away = canvas.read_with(cx, |v, cx| v.focus_handle(cx));
    assert!(
        !canvas.update_in(cx, |_, window, _| away.is_focused(window)),
        "the cursor is in the field"
    );
}

/// The canvas has the keyboard, and a shortcut of the window arrives.
#[track_caller]
fn shortcuts_work(shell: &Entity<Shell>, after: &str, cx: &mut VisualTestContext) {
    cx.run_until_parked();
    let before = regions(shell, cx);
    cx.simulate_keystrokes("ctrl-b");
    cx.run_until_parked();
    assert_ne!(regions(shell, cx), before, "Ctrl+B after {after}");
    cx.simulate_keystrokes("ctrl-b");
    cx.run_until_parked();
    let focus = shell.read_with(cx, |s, cx| s.panels.graph().read(cx).focus_handle(cx));
    assert!(
        shell.update_in(cx, |_, window, _| focus.is_focused(window)),
        "the canvas has the keyboard after {after}"
    );
}

#[gpui_kit::test]
fn shortcuts_work_when_the_graph_on_screen_changes(cx: &mut TestAppContext) {
    let dir = Dir::new("focus");
    let (shell, _events, cx) = open(&dir.0, cx);
    cx.simulate_resize(size(px(1600.0), px(1000.0)));
    let canvas = shell.read_with(cx, |s, _| s.panels.graph().clone());
    canvas.update(cx, |v, cx| v.open_workflow(doc("one"), None, cx));
    type_in_a_field(&shell, cx);
    canvas.update(cx, |v, cx| {
        v.show_for_test(Scope::Subgraph(SubgraphId::new("sg_one")), cx)
    });
    shortcuts_work(&shell, "opening a subgraph", cx);
    type_in_a_field(&shell, cx);
    canvas.update(cx, |v, cx| v.show_for_test(Scope::Root, cx));
    shortcuts_work(&shell, "leaving a subgraph", cx);
    type_in_a_field(&shell, cx);
    canvas.update(cx, |v, cx| v.open_workflow(doc("two"), None, cx));
    shortcuts_work(&shell, "opening a workflow", cx);
    type_in_a_field(&shell, cx);
    cx.simulate_keystrokes("ctrl-pagedown");
    shortcuts_work(&shell, "the next workflow", cx);
    type_in_a_field(&shell, cx);
    cx.simulate_keystrokes("alt-1");
    shortcuts_work(&shell, "a workflow by its number", cx);
    type_in_a_field(&shell, cx);
    cx.simulate_keystrokes("ctrl-alt--");
    shortcuts_work(&shell, "going back", cx);
    type_in_a_field(&shell, cx);
    cx.simulate_keystrokes("ctrl-alt-_");
    shortcuts_work(&shell, "going forward", cx);
    type_in_a_field(&shell, cx);
    cx.simulate_keystrokes("ctrl-tab enter");
    shortcuts_work(&shell, "the switcher", cx);
    type_in_a_field(&shell, cx);
    cx.simulate_keystrokes("ctrl-w");
    shortcuts_work(&shell, "closing a workflow", cx);
    cx.simulate_keystrokes("ctrl-shift-t");
    shortcuts_work(&shell, "reopening it", cx);
    type_in_a_field(&shell, cx);
    cx.dispatch_action(actions::NewDocument);
    shortcuts_work(&shell, "a new workflow", cx);
    let preview = |graph| actions::OpenTemplate {
        graph: std::sync::Arc::new(graph),
        name: "t".into(),
        preview: true,
    };
    cx.dispatch_action(preview(doc("three")));
    shortcuts_work(&shell, "a preview", cx);
}

#[gpui_kit::test]
fn shortcuts_work_after_the_start_screen(cx: &mut TestAppContext) {
    let dir = Dir::new("focus-start");
    let (shell, _events, cx) = open(&dir.0, cx);
    shell.update_in(cx, |s, window, cx| s.show_start_first(window, cx));
    cx.run_until_parked();
    shell.update(cx, |s, cx| {
        s.open_graph(std::sync::Arc::new(doc("one")), None, cx)
    });
    shortcuts_work(&shell, "the start screen", cx);
}

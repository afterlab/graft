//! What is typed in a model's details is in the file beside it without a Save button.

use core::prelude::v1::test;
use std::path::{Path, PathBuf};

use gpui_kit::{AppContext as _, Entity, TestAppContext, VisualTestContext, WeakEntity};
use graft_registry::sidecar;
use graft_tokens::timing;
use serde_json::json;

use super::InfoPane;
use crate::models::view::Row;

fn row(path: &Path) -> Row {
    let entry = json!({"path": path, "name": "net.safetensors", "size": 8, "mtime_ns": 0, "sha256": "ab".repeat(32),
        "format": "safetensors", "detected": {"kind": "lora", "rule": "a test"}});
    Row::new(serde_json::from_value(entry).expect("an entry"))
}

fn folder(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("graft-info-{name}-{}", std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    std::fs::create_dir_all(&dir).expect("a folder");
    dir
}

fn pane<'a>(
    path: &Path,
    cx: &'a mut TestAppContext,
) -> (Entity<InfoPane>, &'a mut VisualTestContext) {
    cx.update(gpui_kit::init);
    let mut made = None;
    let (_, cx) = cx.add_window_view(|window, cx| {
        let pane = cx.new(|cx| InfoPane::new(WeakEntity::new_invalid(), cx));
        made = Some(pane.clone());
        gpui_kit::component::Root::new(pane, window, cx)
    });
    let pane = made.expect("a pane");
    pane.update(cx, |p, cx| p.show(row(path), cx));
    settle(cx);
    (pane, cx)
}

fn settle(cx: &mut VisualTestContext) {
    for _ in 0..3 {
        cx.update(|window, _| window.refresh());
        cx.run_until_parked();
    }
}

fn type_steps(pane: &Entity<InfoPane>, text: &str, cx: &mut VisualTestContext) {
    let steps = pane.read_with(cx, |p, _| p.editors.as_ref().expect("fields").steps.clone());
    cx.update(|window, cx| {
        steps.update(cx, |s, cx| {
            s.set_value("", window, cx);
            s.focus(window, cx);
        })
    });
    cx.simulate_input(text);
}

#[gpui_kit::test]
fn what_is_typed_is_saved_after_a_pause_and_stays_in_the_field(cx: &mut TestAppContext) {
    let dir = folder("pause");
    let file = dir.join("net.safetensors");
    let (pane, cx) = pane(&file, cx);
    assert!(!dir.join("net.json").exists(), "looking changes nothing");
    type_steps(&pane, "28", cx);
    cx.executor().advance_clock(timing::TYPING_PAUSE * 2);
    settle(cx);
    assert_eq!(sidecar::read(&file).defaults.steps, Some(28));
    let notice = |cx: &mut VisualTestContext| pane.read_with(cx, |p, _| p.notice.clone());
    assert_eq!(notice(cx).as_deref(), Some("Saved"));
    cx.executor().advance_clock(timing::SAVED_NOTE * 2);
    settle(cx);
    assert_eq!(notice(cx), None);
    // What cannot be saved is said, and the file keeps the last good value.
    type_steps(&pane, "many", cx);
    cx.executor().advance_clock(timing::TYPING_PAUSE * 2);
    settle(cx);
    assert!(notice(cx).is_some_and(|n| n.starts_with("Not saved: Steps")));
    assert_eq!(sidecar::read(&file).defaults.steps, Some(28));
}

#[gpui_kit::test]
fn another_model_or_closing_loses_nothing(cx: &mut TestAppContext) {
    let dir = folder("next");
    let (first, second) = (dir.join("a.safetensors"), dir.join("b.safetensors"));
    let (pane, cx) = pane(&first, cx);
    type_steps(&pane, "12", cx);
    pane.update(cx, |p, cx| p.show(row(&second), cx));
    settle(cx);
    assert_eq!(sidecar::read(&first).defaults.steps, Some(12));
    assert!(!dir.join("b.json").exists(), "not the other model's file");
}

//! A fault that would stop every run, and Graft's own parts gone: said once, in plain words, with what to do about it.

use gpui_kit::{TestAppContext, VisualTestContext};
use graft_core::EngineEvent;
use graft_engine::{JobId, PauseReason, QueueFault, QueuePause, RunEvent, StorageState};

use super::layout_tests::{Dir, open};
use crate::panels::PanelKind;
use crate::snack;

fn pause(worker: Option<&str>) -> QueuePause {
    QueuePause {
        reason: PauseReason::Fault,
        message: "Paused.".into(),
        folder: Default::default(),
        free: 0,
        needed: 0,
        fault: Some(QueueFault {
            job: JobId("a".into()),
            worker: worker.map(str::to_owned),
            why: "its declarations changed".into(),
            error: "ProtocolError".into(),
        }),
    }
}

#[gpui_kit::test]
fn a_fault_is_said_once_with_what_to_do(cx: &mut TestAppContext) {
    let dir = Dir::new("fault");
    let (shell, events, cx) = open(&dir.0, cx);
    let send = |event, cx: &mut VisualTestContext| {
        events.try_send(event).expect("the bridge listens");
        cx.run_until_parked();
    };
    let paused = |pause: Option<QueuePause>| {
        let mut state = StorageState::default();
        state.paused = pause;
        EngineEvent::Storage {
            state,
            removed: Vec::new(),
        }
    };
    let queued = RunEvent::JobQueued {
        job: JobId("b".into()),
        batch: None,
    };
    send(EngineEvent::Run { run: queued }, cx);
    send(paused(Some(pause(Some("graft-main")))), cx);
    let (text, buttons) = cx.update(|_, cx| snack::shown(cx)).expect("it is said");
    assert!(
        text.starts_with("Python could not start: its declarations changed."),
        "{text}"
    );
    assert!(text.contains("1 run waits"), "{text}");
    assert_eq!(buttons, ["Repair", "Resume", "Show Details"]);
    // More news of the same pause says nothing new.
    cx.update(|_, cx| snack::hide(cx));
    send(paused(Some(pause(Some("graft-main")))), cx);
    assert!(cx.update(|_, cx| snack::shown(cx)).is_none());
    // After Resume the same fault is a new one; without a worker there is nothing to repair.
    send(paused(None), cx);
    send(paused(Some(pause(None))), cx);
    let (_, buttons) = cx.update(|_, cx| snack::shown(cx)).expect("said again");
    assert_eq!(buttons, ["Resume", "Show Details"]);
    // The Queue says it with the same buttons: opened, it takes the message away, and while it is open none comes.
    cx.update(|window, cx| shell.update(cx, |s, cx| s.show_panel(PanelKind::Queue, window, cx)));
    cx.run_until_parked();
    assert!(cx.update(|_, cx| snack::shown(cx)).is_none());
    send(paused(None), cx);
    send(paused(Some(pause(Some("graft-main")))), cx);
    assert!(cx.update(|_, cx| snack::shown(cx)).is_none());
}

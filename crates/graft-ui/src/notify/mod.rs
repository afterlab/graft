//! Run notifications (lane UIQ): when the queue is done (the last running job ended) Graft plays a short
//! chime and shows an OS notification, each switchable in Preferences > General; a failed run says so.
//! The same bridge subscription tells `awake` when a run is going. Options are kept by [`settings`].
//!
//! Mounts: `install` runs once at start-up (it follows every engine bridge made) and `menu_items` adds rows
//! to the menu named by the section (`crate::mounts`).

pub(crate) mod settings;
mod sound;
mod toast;

use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{JobStatus, RunEvent};
use std::{collections::HashSet, sync::Mutex};

use crate::bridge::{BridgeEvent, EngineBridge};
use crate::mounts::Section;

/// The jobs queued or running, and what the finished ones since the queue last emptied came to.
#[derive(Default)]
struct Queue {
    live: HashSet<String>,
    finished: usize,
    failed: usize,
    outputs: usize,
    error: Option<String>,
}

static QUEUE: Mutex<Option<Queue>> = Mutex::new(None);

fn queue<R>(f: impl FnOnce(&mut Queue) -> R) -> R {
    f(QUEUE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(Queue::default))
}

/// Whether any job is queued or running.
pub(crate) fn running() -> bool {
    queue(|q| !q.live.is_empty())
}

pub(crate) fn install(cx: &mut App) {
    settings::init();
    cx.observe_new(|_: &mut EngineBridge, _, cx: &mut Context<EngineBridge>| {
        cx.subscribe_self(|_, event: &BridgeEvent, cx| on_event(&event.0, cx))
            .detach();
    })
    .detach();
}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

fn on_event(event: &EngineEvent, cx: &mut App) {
    let EngineEvent::Run { run } = event else {
        return;
    };
    match run {
        RunEvent::JobQueued { job, .. } | RunEvent::JobStarted { job } => {
            queue(|q| q.live.insert(job.0.clone()));
            crate::awake::sync();
        }
        RunEvent::JobFinished {
            job,
            status,
            outputs,
            error,
        } => {
            let done = queue(|q| {
                q.live.remove(&job.0);
                match status {
                    JobStatus::Cancelled => {}
                    JobStatus::Failed => {
                        q.failed += 1;
                        q.error.get_or_insert_with(|| {
                            error
                                .as_ref()
                                .map(|e| e.message.clone())
                                .unwrap_or_default()
                        });
                    }
                    _ => {
                        q.finished += 1;
                        q.outputs += outputs.len();
                    }
                }
                q.live.is_empty().then(|| std::mem::take(q))
            });
            crate::awake::sync();
            if let Some(q) = done {
                alert(&q, cx);
            }
        }
        _ => {}
    }
}

/// The queue ran dry: chime and notify (a queue that was only cancelled says nothing).
fn alert(q: &Queue, cx: &mut App) {
    if q.finished + q.failed == 0 {
        return;
    }
    let options = settings::get();
    let ok = q.failed == 0;
    let (title, body) = if ok {
        let runs = if q.finished == 1 {
            "Run finished".to_owned()
        } else {
            format!("{} runs finished", q.finished)
        };
        (
            runs,
            format!(
                "{} output{}",
                q.outputs,
                if q.outputs == 1 { "" } else { "s" }
            ),
        )
    } else {
        let first = q
            .error
            .clone()
            .filter(|e| !e.is_empty())
            .unwrap_or_else(|| "See the log for details.".into());
        ("Run failed".to_owned(), first.chars().take(160).collect())
    };
    if options.sound {
        sound::play(ok);
    }
    // Graft in front already shows the run on screen.
    if options.notification && !(options.only_in_background && cx.active_window().is_some()) {
        toast::show(&format!("Graft: {title}"), &body);
    }
}

/// Preferences > General > Test.
pub(crate) fn test_sound() {
    sound::play(true);
}

pub(crate) fn test_notification() {
    toast::show(
        "Graft: Run finished",
        "This is how a finished run looks.",
    );
}

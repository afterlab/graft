//! Run notifications (lane UIQ): when the queue is done (the last running job ended) Graft plays a short
//! chime and shows an OS notification, each switchable in Preferences > Notifications; a failed run says so.
//! The same bridge subscription tells `awake` when a run is going. Options are kept by [`settings`].
//!
//! Mounts: `install` runs once at start-up (it follows every engine bridge made) and `menu_items` adds rows
//! to the menu named by the section (`crate::mounts`).

pub(crate) mod settings;
mod sound;
mod toast;
pub(crate) mod ui;

use gpui_kit::*;
use graft_core::EngineEvent;
use graft_engine::{JobStatus, RunEvent};
use graft_tokens as tk;
use std::{collections::HashSet, sync::Mutex};

use crate::bridge::{BridgeEvent, EngineBridge};
use crate::mounts::Section;
use crate::prefs::{ExtraPage, PrefsWindow};
use crate::widgets::{section_title, text_button};
use ui::{note, page, switch};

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

/// The Preferences page (`crate::prefs` page registry).
pub static PREFS_PAGE: ExtraPage = ExtraPage {
    title: "Notifications",
    enabled: true,
    render,
};

fn render(_: &mut PrefsWindow, _: &mut Window, cx: &mut Context<PrefsWindow>) -> AnyElement {
    let o = settings::get();
    let flip = |change: fn(&mut settings::RunOptions)| {
        cx.listener(move |_, _, _, cx| {
            settings::update(change);
            cx.notify();
        })
    };
    page()
        .child(section_title("When a run finishes"))
        .child(switch("notify-sound", o.sound, "Play a sound").on_click(flip(|o| o.sound = !o.sound)))
        .child(switch("notify-os", o.notification, "Show a desktop notification").on_click(flip(|o| o.notification = !o.notification)))
        .child(switch("notify-bg", o.only_in_background, "Only when Graft is not the window in front").on_click(flip(|o| o.only_in_background = !o.only_in_background)))
        .child(note("It rings once when the whole queue is done, not for each job in it. A run you cancel is silent; a failed run says why."))
        .child(
            div()
                .flex()
                .gap(crate::theme::px_space(tk::Space::S))
                .child(text_button("notify-test-sound", "Test sound", false, true).on_click(|_, _, _| sound::play(true)))
                .child(text_button("notify-test-os", "Test notification", false, true).on_click(|_, _, _| toast::show("Graft: Run finished", "This is how a finished run looks."))),
        )
        .into_any_element()
}

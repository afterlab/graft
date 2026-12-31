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
use graft_engine::RunEvent;
use std::{collections::HashSet, sync::Mutex};

use crate::bridge::{BridgeEvent, EngineBridge};
use crate::mounts::Section;
use crate::queue::span;
use crate::runs::{Drained, Tally};

/// The jobs queued or running.
static LIVE: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn live<R>(f: impl FnOnce(&mut HashSet<String>) -> R) -> R {
    f(LIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashSet::default))
}

/// Whether any job is queued or running.
pub(crate) fn running() -> bool {
    live(|jobs| !jobs.is_empty())
}

pub(crate) fn install(cx: &mut App) {
    cx.observe_new(|_: &mut EngineBridge, _, cx: &mut Context<EngineBridge>| {
        cx.subscribe_self(|_, event: &BridgeEvent, _| on_event(&event.0))
            .detach();
    })
    .detach();
}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

fn on_event(event: &EngineEvent) {
    let EngineEvent::Run { run } = event else {
        return;
    };
    match run {
        RunEvent::JobQueued { job, .. } | RunEvent::JobStarted { job } => {
            live(|jobs| jobs.insert(job.0.clone()));
        }
        RunEvent::JobFinished { job, .. } => {
            live(|jobs| jobs.remove(&job.0));
        }
        _ => return,
    }
    crate::awake::sync();
}

/// What the notification says of a queue that ran dry: "Run finished", "300 runs finished", "12 of 300 runs failed".
fn words(done: &Drained) -> (String, String) {
    let Tally { ok, failed, .. } = done.tally;
    let ran = (ok + failed) as usize;
    let took = span(done.ms());
    if failed == 0 {
        let title = match ran {
            1 => "Run finished".to_owned(),
            n => format!("{n} runs finished"),
        };
        let outputs = match done.outputs {
            1 => "1 output".to_owned(),
            n => format!("{n} outputs"),
        };
        let body = match ran {
            1 => outputs,
            _ => format!("{outputs} in {took}"),
        };
        return (title, body);
    }
    let first = done.error.as_deref().filter(|e| !e.is_empty());
    let first = first.unwrap_or("See the log for details.");
    let first: String = first.chars().take(160).collect();
    match (ran, ok) {
        (1, _) => ("Run failed".to_owned(), first),
        (_, 0) => (
            format!("All {ran} runs failed"),
            format!("The first error: {first}"),
        ),
        _ => (
            format!("{failed} of {ran} runs failed"),
            format!("{ok} finished in {took}. The first error: {first}"),
        ),
    }
}

/// The queue ran dry (`Shell::follow_queue`): chime and notify, once for all of it.
#[cfg(not(test))]
pub(crate) fn alert(done: &Drained, cx: &mut App) {
    let options = settings::get();
    if options.sound {
        sound::play(done.tally.failed == 0);
    }
    // Graft in front already shows the run on screen.
    if options.notification && !(options.only_in_background && cx.active_window().is_some()) {
        let (title, body) = words(done);
        toast::show(&format!("Graft: {title}"), &body);
    }
}

#[cfg(test)]
thread_local! {
    /// What the tests of this thread were alerted to: they neither chime nor reach the desktop.
    pub(crate) static ALERTS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(test)]
pub(crate) fn alert(done: &Drained, _cx: &mut App) {
    ALERTS.with_borrow_mut(|said| said.push(words(done).0));
}

/// Preferences > General > Test.
pub(crate) fn test_sound() {
    sound::play(true);
}

pub(crate) fn test_notification() {
    toast::show("Graft: Run finished", "This is how a finished run looks.");
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::prelude::v1::test;

    #[test]
    fn the_notification_counts_what_failed() {
        let said = |ok, failed| {
            let mut done = Drained::default();
            (done.tally.ok, done.tally.failed) = (ok, failed);
            done.outputs = ok as usize;
            done.error = (failed > 0).then(|| "out of memory".into());
            words(&done)
        };
        assert_eq!(said(1, 0), ("Run finished".into(), "1 output".into()));
        assert_eq!(said(6, 0).0, "6 runs finished");
        assert_eq!(said(0, 1), ("Run failed".into(), "out of memory".into()));
        let (title, body) = said(4, 2);
        assert_eq!(title, "2 of 6 runs failed");
        assert!(
            body.starts_with("4 finished in ") && body.ends_with("The first error: out of memory")
        );
        assert_eq!(said(0, 3).0, "All 3 runs failed");
    }
}

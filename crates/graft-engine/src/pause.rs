//! The pause of the queue. There is one, for whatever reason: the person (or an agent) paused it, its runs cannot go on
//! (`fault`), or the disk is short of room (`Inner::make_room`). The run that goes ends as usual, waiting jobs keep their
//! places, and no other starts. A pause for room ends by itself; the others last until somebody resumes the queue.

use crate::{
    runtime::{Inner, Runtime},
    storage::{PauseReason, QueuePause, off_thread},
};

impl Inner {
    /// The pause somebody made, or one for a fault.
    pub(crate) fn paused_by(&self) -> Option<QueuePause> {
        crate::lock(&self.asked_pause).clone()
    }

    /// Why the queue starts no job. What somebody asked for comes first: it stays when there is room again.
    pub(crate) fn pause(&self) -> Option<QueuePause> {
        self.paused_by().or_else(|| self.storage.paused())
    }

    /// The turns follow the pause.
    pub(crate) fn hold_turns(&self) {
        // One at a time, so that the last word is the newest.
        let asked = crate::lock(&self.asked_pause);
        self.turns
            .hold(asked.is_some() || self.storage.paused().is_some());
    }

    fn set_pause(&self, pause: Option<QueuePause>) {
        *crate::lock(&self.asked_pause) = pause;
        self.hold_turns();
        self.storage.resumed.notify_waiters();
        self.storage_changed(Vec::new());
    }

    /// Pauses for a fault; a pause that is there already stays.
    pub(crate) fn pause_for(&self, pause: QueuePause) {
        if self.paused_by().is_none() {
            self.log("error", "queue", pause.message.clone());
            self.set_pause(Some(pause));
        }
    }

    pub(crate) fn end_pause(&self) {
        // The next failure is the first one again.
        *crate::lock(&self.last_failure) = None;
        self.log("info", "queue", "The queue goes on".into());
        self.set_pause(None);
    }
}

impl Runtime {
    /// Pauses the queue after the runs that go now. `agent`: an agent asks, not the person; it changes nothing about a
    /// pause the person made.
    pub fn pause_queue(&self, agent: bool) -> QueuePause {
        if let Some(pause) = self.inner.paused_by()
            && (agent || pause.reason != PauseReason::Agent)
        {
            return pause;
        }
        let (reason, who) = match agent {
            true => (PauseReason::Agent, "Paused by an agent"),
            false => (PauseReason::User, "Paused by the user"),
        };
        let pause = QueuePause {
            reason,
            message: format!(
                "{who}. No run starts until the queue is resumed: Resume in the Run widget of the Graft app."
            ),
            folder: Default::default(),
            free: 0,
            needed: 0,
            fault: None,
        };
        self.inner
            .log("info", "queue", "The queue is paused".into());
        self.inner.set_pause(Some(pause.clone()));
        pause
    }

    /// Ends the pause somebody made, or the one for a fault, and looks at the disk again; gives the reason when the queue still waits.
    pub async fn resume_queue(&self) -> Option<QueuePause> {
        if self.inner.paused_by().is_some() {
            self.inner.end_pause();
        }
        let outputs = self.inner.outputs_dir();
        off_thread(&self.inner, move |i| i.make_room(Some(&outputs))).await;
        self.queue_pause()
    }

    /// What may still be written to the outputs before Graft pauses for room (or None: the disk does not tell).
    pub fn room(&self) -> Option<u64> {
        let free = self.inner.storage.free(&self.inner.outputs_dir())?;
        Some(free.saturating_sub(self.inner.storage.limits().keep_free))
    }

    /// Why the queue starts no job now.
    pub fn queue_pause(&self) -> Option<QueuePause> {
        self.inner.pause()
    }
}

#[cfg(test)]
#[path = "pause_tests.rs"]
mod tests;

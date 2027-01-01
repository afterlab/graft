//! The queue pauses by itself when its runs cannot go on: at once when a worker does not start, and when two runs in a row
//! stop with the same error that is not about their own values. The runs that wait are kept, so a long batch is never used
//! up on a fault that would stop each of them. A run with a bad value of its own fails alone, and the next one starts.

use crate::{
    exec::JobState,
    jobs::{ErrorSummary, JobId, JobStatus},
    runtime::Inner,
    storage::{PauseReason, QueueFault, QueuePause},
};
use graft_workers::{EnvId, WorkerError};

/// The failure of the run that ended last, as far as the next one is compared with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Failure {
    /// The batch of the run, by its first job.
    batch: Option<JobId>,
    node: Option<String>,
    kind: String,
    message: String,
}

impl Failure {
    fn of(state: &JobState, error: &ErrorSummary) -> Self {
        // Amounts of memory and the exit of a worker differ from run to run.
        let vary = ["out_of_memory", "worker_crashed"].contains(&error.kind.as_str());
        let message = error.message.chars();
        Self {
            batch: state.batch.clone(),
            node: error.node.clone(),
            kind: error.kind.clone(),
            message: message.filter(|c| !(vary && c.is_ascii_digit())).collect(),
        }
    }

    /// The same fault, and none of the values a run has for itself: the runs of a batch differ in nothing but their seeds,
    /// and a worker, its packages and its protocol are the same for all runs.
    fn again(&self, now: &Self) -> bool {
        let same = self.kind == now.kind && self.message == now.message;
        let batch = self.batch.is_some() && self.batch == now.batch && self.node == now.node;
        let machine = ["worker_crashed", "dependency", "protocol"].contains(&now.kind.as_str());
        same && (batch || machine)
    }
}

/// A worker that did not start.
#[derive(Clone, Debug)]
pub(crate) struct NoStart {
    env: EnvId,
    why: String,
    error: String,
}

impl NoStart {
    pub fn new(env: &EnvId, e: &WorkerError) -> Self {
        Self {
            env: env.clone(),
            why: in_plain_words(e),
            error: e.to_string(),
        }
    }
}

fn in_plain_words(e: &WorkerError) -> String {
    let text = e.to_string();
    match e {
        // What a second Graft did to the files of the first one.
        _ if text.contains("declarations changed") => {
            "Graft's Python files are not the ones this window was started with: another Graft was opened or installed meanwhile".into()
        }
        WorkerError::Env(_) => "its packages are not set up".into(),
        WorkerError::Init(_) => "a node pack could not be loaded".into(),
        WorkerError::Crashed { .. } => "it ended while it was starting".into(),
        WorkerError::Disabled => "it ended several times in a row".into(),
        WorkerError::StartupTimeout(_) => "it took too long".into(),
        _ => "its program could not be run".into(),
    }
}

impl Inner {
    /// A run ended, and the next one has not started. Pauses the queue when that one would fail for the same reason.
    pub(crate) fn run_ended(
        &self,
        state: &JobState,
        status: JobStatus,
        error: Option<&ErrorSummary>,
    ) {
        let (error, no_start) = match (status, error) {
            (JobStatus::Failed, Some(error)) => (error, crate::lock(&state.no_start).clone()),
            // It says nothing about the others.
            (JobStatus::Cancelled, _) => return,
            _ => return *crate::lock(&self.last_failure) = None,
        };
        let now = Failure::of(state, error);
        let before = crate::lock(&self.last_failure).replace(now.clone());
        let again = before.is_some_and(|b| b.again(&now));
        if !(no_start.is_some() || again) || !self.others_wait(&state.id) {
            return;
        }
        let message = match &no_start {
            Some(no) => format!(
                "Paused: Python could not start, because {}. The runs that wait are kept. Press Repair in the Queue of the Graft app, or Resume to try again.",
                no.why
            ),
            None => format!(
                "Paused: two runs in a row stopped with the same error, and the others would too. They are kept. The error: {}. Press Resume when it is put right, or to go on all the same.",
                error.message.trim_end_matches('.')
            ),
        };
        let fault = QueueFault {
            job: state.id.clone(),
            worker: no_start.as_ref().map(|no| no.env.0.clone()),
            why: no_start
                .as_ref()
                .map_or_else(|| error.message.clone(), |no| no.why.clone()),
            error: no_start.map_or_else(|| error.message.clone(), |no| no.error),
        };
        self.pause_for(QueuePause {
            reason: PauseReason::Fault,
            message,
            folder: Default::default(),
            free: 0,
            needed: 0,
            fault: Some(fault),
        });
    }

    /// Runs besides this one have not started.
    fn others_wait(&self, job: &JobId) -> bool {
        let jobs = crate::lock(&self.jobs);
        let waits =
            |s: &JobState| matches!(*s.status.borrow(), JobStatus::Queued | JobStatus::Compiling);
        (jobs.values()).any(|s| s.id != *job && !s.cancel.is_set() && waits(s))
    }

    /// The runs were taken back: a pause for a fault kept nothing but them, and the next run may try.
    pub(crate) fn forget_fault(&self) {
        let fault = self
            .paused_by()
            .is_some_and(|p| p.reason == PauseReason::Fault);
        if fault && !self.others_wait(&JobId(String::new())) {
            self.end_pause();
        }
    }
}

#[cfg(test)]
#[path = "fault_tests.rs"]
mod tests;

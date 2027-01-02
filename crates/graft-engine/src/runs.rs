//! The runs as a whole, for who lists and steers them: one line of each, how the batches stand, and the log of each of the
//! newest runs. A batch keeps its counts also when its oldest runs are no longer kept (`Inner::retire`).

use crate::{
    exec::JobState,
    jobs::{ErrorSummary, JobBatch, JobId, JobStatus, NodeRunState},
    queue::RunOutline,
    runtime::{Inner, Runtime},
};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    sync::{Arc, Mutex},
};

/// Batches whose counts are kept.
const KEEP_BATCHES: usize = 200;
/// Ended runs whose log is kept.
const KEEP_LOGS: usize = 50;
/// Of one run: lines, their bytes together, and the letters of one line.
const LINES: usize = 200;
const BYTES: usize = 32 * 1024;
const LINE: usize = 1000;
const WARNINGS: usize = 50;
/// A time left is told from so many ended runs on.
const TIMED_RUNS: usize = 3;

/// A run in short.
#[derive(Clone, Debug)]
pub struct RunState {
    pub job: JobId,
    pub batch: Option<JobBatch>,
    /// The agent that began it; none: the user.
    pub by: Option<String>,
    pub title: String,
    pub status: JobStatus,
    pub node: Option<String>,
    pub step: Option<[u32; 2]>,
    pub elapsed_ms: Option<u64>,
    pub error: Option<String>,
    pub values: BTreeMap<String, serde_json::Value>,
}

/// How a batch stands.
#[derive(Clone, Debug)]
pub struct BatchState {
    pub first: JobId,
    pub by: Option<String>,
    pub title: String,
    pub total: u32,
    pub done: u32,
    /// In the order of the batch, also those that are no longer kept.
    pub failed: Vec<JobId>,
    pub cancelled: Vec<JobId>,
    pub running: u32,
    pub waiting: u32,
    pub left_ms: Option<u64>,
}

/// What is kept of the log of a run.
#[derive(Clone, Debug)]
pub struct LoggedRun {
    pub status: JobStatus,
    pub error: Option<ErrorSummary>,
    /// Node and message.
    pub warnings: Vec<(String, String)>,
    /// Oldest first.
    pub lines: Vec<String>,
    /// Where among `lines` the first error came.
    pub error_at: Option<usize>,
    /// It is not among the newest runs any more: nothing but the error is left.
    pub dropped: bool,
}

/// The counts of a batch, by the place of each run in it.
#[derive(Default)]
struct Tally {
    by: Option<String>,
    title: String,
    total: u32,
    done: BTreeSet<u32>,
    failed: BTreeMap<u32, JobId>,
    cancelled: BTreeMap<u32, JobId>,
    /// How long the runs took that ended by themselves.
    ms: Vec<u64>,
    /// What its first compiled run showed, for those queued after that.
    outline: Option<Arc<RunOutline>>,
}

impl Tally {
    fn has(&self, index: u32) -> bool {
        self.done.contains(&index)
            || self.failed.contains_key(&index)
            || self.cancelled.contains_key(&index)
    }

    fn over(&self) -> bool {
        self.done.len() + self.failed.len() + self.cancelled.len() >= self.total as usize
    }

    /// The middle of the times so far for each run that is left, without what the running ones have behind them.
    fn left_ms(&self, running: &[u64], waiting: u32) -> Option<u64> {
        if self.ms.len() < TIMED_RUNS || (running.is_empty() && waiting == 0) {
            return None;
        }
        let mut ms = self.ms.clone();
        ms.sort_unstable();
        let one = ms[ms.len() / 2];
        let going: u64 = running.iter().map(|spent| one.saturating_sub(*spent)).sum();
        Some(going + one * u64::from(waiting))
    }
}

#[derive(Default)]
pub(crate) struct Batches(Mutex<BTreeMap<JobId, Tally>>);

impl Batches {
    pub fn know(&self, batch: &JobId, outline: Arc<RunOutline>) {
        if let Some(tally) = crate::lock(&self.0).get_mut(batch) {
            tally.outline = Some(outline);
        }
    }

    pub fn outline(&self, batch: &JobId) -> Option<Arc<RunOutline>> {
        crate::lock(&self.0).get(batch)?.outline.clone()
    }

    /// A run is queued. One that comes back after it was cancelled no longer counts as that.
    pub fn joined(&self, state: &JobState) {
        let Some(batch) = &state.place else { return };
        let mut all = crate::lock(&self.0);
        let tally = all.entry(batch.first.clone()).or_default();
        tally.total = batch.total;
        if tally.title.is_empty() {
            tally.title = crate::lock(&state.snap).graph_title.clone();
            tally.by.clone_from(&state.by);
        }
        tally.cancelled.remove(&batch.index);
        tally.failed.remove(&batch.index);
        while all.len() > KEEP_BATCHES {
            let old = all.iter().find(|(_, t)| t.over()).map(|(id, _)| id.clone());
            match old {
                Some(old) => drop(all.remove(&old)),
                None => break,
            }
        }
    }

    /// A run is about to be seen to end.
    pub fn ended(&self, state: &JobState, status: JobStatus) {
        let Some(batch) = &state.place else { return };
        let mut all = crate::lock(&self.0);
        let Some(tally) = all.get_mut(&batch.first) else {
            return;
        };
        match status {
            JobStatus::Succeeded => drop(tally.done.insert(batch.index)),
            JobStatus::Failed => drop(tally.failed.insert(batch.index, state.id.clone())),
            JobStatus::Cancelled => drop(tally.cancelled.insert(batch.index, state.id.clone())),
            _ => return,
        }
        if status != JobStatus::Cancelled
            && let Some(ms) = state.elapsed_ms()
        {
            tally.ms.push(ms);
        }
    }
}

/// The last lines of one run.
#[derive(Default)]
pub(crate) struct JobLog {
    lines: VecDeque<String>,
    bytes: usize,
    /// Lines that made room for newer ones.
    gone: usize,
    /// The number of the first error's line, counted from the first line of all.
    error_at: Option<usize>,
    warnings: Vec<(String, String)>,
    dropped: bool,
}

impl JobLog {
    pub fn add(&mut self, source: &str, message: &str) {
        if self.dropped {
            return;
        }
        for line in message.lines() {
            // A progress bar writes over its own line.
            let line = line.trim_end().rsplit('\r').next().unwrap_or_default();
            if line.trim().is_empty() {
                continue;
            }
            let mut line = match source.starts_with("worker:") {
                true => line.to_owned(),
                false => format!("{source}: {line}"),
            };
            if let Some((end, _)) = line.char_indices().nth(LINE) {
                line.truncate(end);
                line.push('…');
            }
            if self.twice(&line) {
                continue;
            }
            self.bytes += line.len();
            self.lines.push_back(line);
            while self.lines.len() > LINES || self.bytes > BYTES {
                let old = self.lines.pop_front().unwrap_or_default();
                self.bytes -= old.len();
                self.gone += 1;
            }
        }
    }

    /// What a node logs arrives two times, as the node's and as its worker's: the one with the node's name stays.
    fn twice(&mut self, line: &str) -> bool {
        const NEAR: usize = 50;
        let Some((_, said)) = line.split_once(": ") else {
            return false;
        };
        let other = match (line.starts_with("node:"), line.starts_with('[')) {
            (true, _) => "[",
            (_, true) => "node:",
            _ => return false,
        };
        let said = format!(": {said}");
        let near = self.lines.len().saturating_sub(NEAR);
        let same = |l: &String| l.starts_with(other) && l.ends_with(&said);
        let at = self.lines.iter().skip(near).position(same);
        match at {
            Some(at) if other == "[" => {
                let old = &mut self.lines[near + at];
                self.bytes = self.bytes + line.len() - old.len();
                line.clone_into(old);
                true
            }
            at => at.is_some(),
        }
    }

    pub fn warn(&mut self, node: &str, message: &str) {
        let warning = (node.to_owned(), message.to_owned());
        if !self.dropped && self.warnings.len() < WARNINGS && !self.warnings.contains(&warning) {
            self.warnings.push(warning);
        }
    }

    /// The first error comes here.
    pub fn error(&mut self) {
        self.error_at.get_or_insert(self.gone + self.lines.len());
    }

    fn clear(&mut self) {
        *self = Self {
            dropped: true,
            ..Self::default()
        };
    }
}

impl Inner {
    /// What a worker, or what serves it, says belongs to the run that has the worker.
    pub(crate) fn log_of_worker(&self, source: &str, message: &str) {
        let Some(job) = self.turns.worker_job() else {
            return;
        };
        let state = crate::lock(&self.jobs).get(&job).cloned();
        if let Some(state) = state {
            crate::lock(&state.log).add(source, message);
        }
    }

    /// A run ended: of the older ones no log is kept.
    pub(crate) fn keep_log(&self, state: &JobState) {
        if state.elapsed_ms().is_none() {
            return;
        }
        let old = {
            let mut kept = crate::lock(&self.with_log);
            kept.push_back(state.id.clone());
            (kept.len() > KEEP_LOGS).then(|| kept.pop_front()).flatten()
        };
        let old = old.and_then(|id| crate::lock(&self.jobs).get(&id).cloned());
        if let Some(old) = old {
            crate::lock(&old.log).clear();
        }
    }
}

impl Runtime {
    /// Every run that is kept, the newest first.
    pub fn runs(&self) -> Vec<RunState> {
        let jobs: Vec<_> = crate::lock(&self.inner.jobs).values().cloned().collect();
        jobs.iter().rev().map(|s| s.in_short()).collect()
    }

    /// The agent that began this run; none: the user, or it is not kept any more.
    pub fn begun_by(&self, job: &JobId) -> Option<String> {
        crate::lock(&self.inner.jobs).get(job)?.by.clone()
    }

    /// Every batch whose counts are kept, the newest first.
    pub fn batches(&self) -> Vec<BatchState> {
        let jobs: Vec<_> = crate::lock(&self.inner.jobs).values().cloned().collect();
        let all = crate::lock(&self.inner.batches.0);
        let mut live: BTreeMap<&JobId, (Vec<u64>, u32)> = BTreeMap::new();
        for state in &jobs {
            let Some(batch) = &state.place else { continue };
            // One that ends this moment is counted there already.
            if all.get(&batch.first).is_none_or(|t| t.has(batch.index)) {
                continue;
            }
            let of = live.entry(&batch.first).or_default();
            match *state.status.borrow() {
                JobStatus::Queued => of.1 += 1,
                JobStatus::Compiling | JobStatus::Running => {
                    of.0.push(state.elapsed_ms().unwrap_or(0));
                }
                _ => {}
            }
        }
        let state = |(first, t): (&JobId, &Tally)| {
            let (running, waiting) = live.get(first).cloned().unwrap_or_default();
            BatchState {
                first: first.clone(),
                by: t.by.clone(),
                title: t.title.clone(),
                total: t.total,
                done: t.done.len() as u32,
                failed: t.failed.values().cloned().collect(),
                cancelled: t.cancelled.values().cloned().collect(),
                running: running.len() as u32,
                waiting,
                left_ms: t.left_ms(&running, waiting),
            }
        };
        all.iter().rev().map(state).collect()
    }

    /// What is kept of the log of a run.
    pub fn run_log(&self, job: &JobId) -> Option<LoggedRun> {
        let state = crate::lock(&self.inner.jobs).get(job).cloned()?;
        let (status, error) = {
            let snap = crate::lock(&state.snap);
            (snap.status, snap.error.clone())
        };
        let log = crate::lock(&state.log);
        Some(LoggedRun {
            status,
            error,
            warnings: log.warnings.clone(),
            lines: log.lines.iter().cloned().collect(),
            error_at: log.error_at.map(|at| at.saturating_sub(log.gone)),
            dropped: log.dropped,
        })
    }
}

impl JobState {
    fn in_short(&self) -> RunState {
        let snap = crate::lock(&self.snap);
        let node = snap.current.clone();
        let step = match node.as_ref().and_then(|n| snap.nodes.get(n)) {
            Some(NodeRunState::Running { step, total, .. }) if *total > 0 => Some([*step, *total]),
            _ => None,
        };
        RunState {
            job: self.id.clone(),
            batch: self.place.clone(),
            by: self.by.clone(),
            title: snap.graph_title.clone(),
            status: snap.status,
            node,
            step,
            elapsed_ms: self.elapsed_ms(),
            error: snap.error.as_ref().map(|e| e.message.clone()),
            values: snap.values.clone(),
        }
    }
}

#[cfg(test)]
#[path = "runs_tests.rs"]
mod tests;

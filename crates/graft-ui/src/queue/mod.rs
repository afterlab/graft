//! The queue (lane UIQ): moving waiting jobs (run next, earlier, later, remove), opening a job's
//! workflow in a new tab, and the history of finished jobs kept between sessions. The panel itself
//! is `runs::QueuePanel`, which calls into this module.
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};

use gpui_kit::*;
use graft_core::{KeptRun, LocalEngine};
use graft_engine::{JobId, JobStatus, NodeRunState, OutputKind, OutputRecord};
use serde::{Deserialize, Serialize};

use crate::canvas::CanvasView;
use crate::mounts::Section;
use crate::runs::{BatchState, BatchTag, Drained, JobRun, Tally, running_words};

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// Finished runs kept in the history file. Past it the oldest batch loses runs first, those that failed last.
const KEEP_PAST: usize = 5000;
/// The newest of them, kept with every node's timing. Older ones keep how they ended, their files and their seeds.
const KEEP_NODES: usize = 200;
/// How much of an error's details the history keeps (its end, where a Python traceback names the error), and how
/// much of an older one's.
const KEEP_DETAIL: usize = 4000;
const KEEP_OLD_DETAIL: usize = 1000;
/// The history file is written this long after a change at most, so that quick runs share one writing.
pub(crate) const WRITE_AFTER: Duration = Duration::from_secs(2);

/// One node of a job, for the timeline: what it did and when, in milliseconds from the job's start.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct PastNode {
    /// The node path as the engine names it, and the name its card had.
    pub node: String,
    pub title: String,
    /// `done`, `cached`, `failed`, `cancelled`, `held`, `not run`, `queued` or what a running node does now.
    pub state: String,
    /// What the run held it for.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held: Option<String>,
    #[serde(default)]
    pub start: Option<u64>,
    #[serde(default)]
    pub ms: Option<u64>,
}

/// The batch a run belonged to. The key is the batch's number in its session, with the session's start time.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct PastBatch {
    pub key: String,
    pub index: u32,
    pub total: Option<u32>,
}

/// The key of a batch in the history.
pub(crate) fn batch_key(id: u64, session: u64) -> String {
    format!("{session}-{id}")
}

impl PastBatch {
    pub(crate) fn new(tag: BatchTag, session: u64) -> Self {
        Self {
            key: batch_key(tag.id, session),
            index: tag.index,
            total: tag.total,
        }
    }
}

/// One finished job as the history file keeps it (and, in the details, one that still runs). Files written
/// before 0.1.0-alpha.5 have none of the fields with a default.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Past {
    pub id: String,
    pub title: String,
    /// `succeeded`, `failed` or `cancelled` (in the details also `running` and `queued`).
    pub status: String,
    /// Seconds since the Unix epoch when it ended.
    pub finished: u64,
    pub ms: Option<u64>,
    pub error: Option<String>,
    /// The path of the node that failed.
    #[serde(default)]
    pub failed_node: Option<String>,
    /// The error's details (a traceback), for Copy.
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub nodes: Vec<PastNode>,
    #[serde(default)]
    pub batch: Option<PastBatch>,
    /// What a failed run needs to run again, also after a restart.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub again: Option<KeptRun>,
    /// Its workflow as the estimates know it (`canvas::CanvasView::work_id`), whether it computed anything, and the size
    /// of the files it saved.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub work: Option<u64>,
    #[serde(default)]
    pub computed: bool,
    #[serde(default)]
    pub bytes: u64,
    /// The values it was given in place of those of the workflow, by `node:port`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, serde_json::Value>,
    /// The files it saved.
    pub outputs: Vec<PathBuf>,
    /// The files it only previewed: they go when Graft closes, so the history file does not name them.
    #[serde(skip)]
    pub previews: Vec<PathBuf>,
}

impl Past {
    /// The job as the board knows it; `name` gives the title of a node path.
    pub(crate) fn of(
        run: &JobRun,
        outputs: &[OutputRecord],
        session: u64,
        name: impl Fn(&str) -> String,
    ) -> Self {
        let files = |kind| {
            let of_kind = outputs.iter().filter(move |o| o.kind == kind);
            of_kind.map(|o| o.path.clone()).collect::<Vec<_>>()
        };
        let total = run.elapsed_ms();
        let nodes = run.nodes.iter().map(|n| {
            let since = |at: std::time::Instant| {
                let job = run.started?;
                Some(at.saturating_duration_since(job).as_millis() as u64)
            };
            let start = n.started.and_then(since).or_else(|| {
                let ended = n.ended.and_then(since)?;
                Some(ended.saturating_sub(n.ms?))
            });
            PastNode {
                node: n.node.clone(),
                title: name(&n.node),
                state: match (&n.state, &n.held) {
                    (NodeRunState::Skipped, Some(_)) => "held".to_owned(),
                    (state, _) => node_state(state),
                },
                held: n.held.clone(),
                start,
                // One that did not end by itself took until the job ended (or until now).
                ms: n.ms.or_else(|| Some(total?.saturating_sub(start?))),
            }
        });
        let error = run.error.as_ref();
        Self {
            id: run.id.0.clone(),
            title: if run.title.is_empty() {
                "Workflow".to_owned()
            } else {
                run.title.clone()
            },
            status: match run.status {
                JobStatus::Succeeded => "succeeded",
                JobStatus::Cancelled => "cancelled",
                JobStatus::Failed => "failed",
                JobStatus::Running => "running",
                JobStatus::Queued | JobStatus::Compiling => "queued",
            }
            .to_owned(),
            finished: now(),
            ms: total,
            error: error.map(|e| e.message.clone()),
            failed_node: error.and_then(|e| e.node.clone()),
            detail: error.and_then(|e| e.detail.as_deref()).map(tail),
            nodes: nodes.collect(),
            batch: run.batch.map(|tag| PastBatch::new(tag, session)),
            again: None,
            work: run.work,
            computed: run.computed() && !run.holds(),
            bytes: run.bytes,
            values: BTreeMap::new(),
            outputs: files(OutputKind::Saved),
            previews: files(OutputKind::Preview),
        }
    }

    /// "Steps 30, CFG 3.5": what set this run apart from the others of its batch. None: nothing did.
    pub(crate) fn given(&self) -> Option<String> {
        given(&self.values)
    }

    /// Graft quits while it waits or runs.
    pub(crate) fn end_as_cancelled(&mut self) {
        "cancelled".clone_into(&mut self.status);
        for node in &mut self.nodes {
            node.state = match node.state.as_str() {
                "done" | "cached" | "failed" | "cancelled" | "held" | "not run" => continue,
                "queued" => "not run".to_owned(),
                _ => "cancelled".to_owned(),
            };
        }
    }

    pub(crate) fn failed(&self) -> bool {
        self.status == "failed"
    }

    /// Every result file, the saved ones first.
    pub(crate) fn files(&self) -> impl Iterator<Item = &PathBuf> {
        self.outputs.iter().chain(&self.previews)
    }

    /// The name of the node that failed.
    pub(crate) fn failed_title(&self) -> Option<&str> {
        let path = self.failed_node.as_deref()?;
        let node = self.nodes.iter().find(|n| n.node == path);
        Some(node.map_or(path, |n| n.title.as_str()))
    }

    /// The node that took longest, when there are two or more to compare.
    pub(crate) fn slowest(&self) -> Option<usize> {
        let timed = self.nodes.iter().enumerate();
        let timed: Vec<(usize, u64)> = timed
            .filter_map(|(i, n)| Some((i, n.ms.filter(|_| n.start.is_some())?)))
            .collect();
        (timed.len() > 1)
            .then(|| timed.into_iter().max_by_key(|t| t.1))
            .flatten()
            .map(|(i, _)| i)
    }

    /// The whole error, as Copy puts it on the clipboard.
    pub(crate) fn error_text(&self) -> String {
        let message = self.error.as_deref().unwrap_or("The run failed.");
        let mut text = match self.failed_title() {
            Some(node) => format!("{}: {node}: {message}", self.title),
            None => format!("{}: {message}", self.title),
        };
        if let Some(detail) = &self.detail {
            text.push_str("\n\n");
            text.push_str(detail);
        }
        text
    }
}

fn node_state(state: &NodeRunState) -> String {
    match state {
        NodeRunState::Queued => "queued".into(),
        NodeRunState::Cached => "cached".into(),
        NodeRunState::Running {
            step,
            total,
            activity,
        } => running_words(*step, *total, activity),
        NodeRunState::Done { .. } => "done".into(),
        NodeRunState::Failed { .. } => "failed".into(),
        NodeRunState::Skipped => "not run".into(),
        NodeRunState::Cancelled => "cancelled".into(),
    }
}

/// The last part of a long text, from a whole character on.
fn tail(text: &str) -> String {
    tail_of(text, KEEP_DETAIL)
}

fn tail_of(text: &str, keep: usize) -> String {
    let mut from = text.len().saturating_sub(keep);
    while !text.is_char_boundary(from) {
        from += 1;
    }
    text[from..].to_owned()
}

/// Seconds since the Unix epoch.
pub(crate) fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn local(at: u64, zone: &TimeZone) -> Option<ZonedDateTime> {
    let at = Timestamp::from_second(i64::try_from(at).ok()?).ok()?;
    Some(at.to_zoned_datetime(zone.clone()))
}

/// The time of day a moment had here, "14:05".
pub(crate) fn clock(at: u64) -> String {
    local(at, &TimeZone::system()).map_or_else(String::new, |t| t.strftime("%H:%M").to_string())
}

/// The day of a moment as the history heads it: "Today", "Yesterday", "Mon 14 Dec", with the year when it is
/// another one.
pub(crate) fn day(at: u64, now: u64, zone: &TimeZone) -> String {
    let (Some(at), Some(now)) = (local(at, zone), local(now, zone)) else {
        return "Earlier".to_owned();
    };
    let (date, today) = (at.date(), now.date());
    if date == today {
        "Today".to_owned()
    } else if today.yesterday().is_ok_and(|d| d == date) {
        "Yesterday".to_owned()
    } else if date.year() == today.year() {
        at.strftime("%a %-d %b").to_string()
    } else {
        at.strftime("%a %-d %b %Y").to_string()
    }
}

/// A batch as the history keeps it: how all its runs ended, also those that are not listed (any more, or because
/// they were cancelled before they started).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Batch {
    pub key: String,
    /// None: Run Until Cancelled.
    pub total: Option<u32>,
    pub tally: Tally,
    /// From its first start to its last end.
    pub ms: Option<u64>,
}

impl Batch {
    /// How many runs it has: as many as were asked for, or as have ended.
    pub(crate) fn count(&self) -> usize {
        self.total.unwrap_or(0).max(self.tally.done()) as usize
    }

    pub(crate) fn of(batch: &BatchState, session: u64) -> Self {
        let took = |start: Instant| {
            let end = batch.ended.unwrap_or_else(Instant::now);
            end.saturating_duration_since(start).as_millis() as u64
        };
        Self {
            key: batch_key(batch.id, session),
            total: batch.total,
            tally: batch.tally,
            ms: batch.started.map(took),
        }
    }
}

/// What the queue came to while nobody looked: shown in the status bar until it is opened.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct Summary {
    /// The workflow, when all runs were of one.
    pub title: Option<String>,
    pub tally: Tally,
    pub ms: u64,
    /// The run a click opens: the first that failed, else the last.
    pub show: Option<String>,
}

impl Summary {
    /// Adds what the queue came to now to what was not looked at yet.
    fn add(&mut self, done: &Drained) {
        let first = self.tally.done() == 0;
        if first || self.title != done.title {
            self.title = done.title.clone().filter(|_| first);
        }
        if first || (self.tally.failed == 0 && done.show.is_some()) {
            self.show = done.show.as_ref().map(|id| id.0.clone());
        }
        self.tally.ok += done.tally.ok;
        self.tally.failed += done.tally.failed;
        self.tally.cancelled += done.tally.cancelled;
        self.ms += done.ms();
    }
}

/// The history file (`<data_dir>/ui/run-history.json`), newest first. Releases before 0.1.5 kept another file
/// (`queue-history.json`, a list of runs): it is read when there is no newer one, and left as it is.
#[derive(Default, Deserialize)]
struct Stored {
    runs: Vec<Past>,
    #[serde(default)]
    batches: Vec<Batch>,
    #[serde(default)]
    summary: Option<Summary>,
    #[serde(default)]
    stopped: Vec<String>,
}

/// The same, written from what the history holds.
#[derive(Serialize)]
struct Writing<'a> {
    runs: Vec<&'a Past>,
    batches: &'a [Batch],
    summary: &'a Option<Summary>,
    #[serde(skip_serializing_if = "<[String]>::is_empty")]
    stopped: &'a [String],
}

#[derive(Debug, Default)]
pub(crate) struct History {
    path: Option<PathBuf>,
    items: Vec<Arc<Past>>,
    batches: Vec<Batch>,
    summary: Option<Summary>,
    /// Runs that were stopped before they began, the newest last: they are not listed, and a chat that started them says
    /// what became of them.
    stopped: Vec<String>,
    /// Counts the changes; and the one the file has, which also keeps two writings apart.
    changes: u64,
    written: Arc<Mutex<u64>>,
    /// How many runs were looked at to find those of a batch (tests).
    #[cfg(test)]
    pub(crate) looked: usize,
}

/// The history as it was at one moment, to write on another thread.
pub(crate) struct Snapshot {
    path: PathBuf,
    items: Vec<Arc<Past>>,
    batches: Vec<Batch>,
    summary: Option<Summary>,
    stopped: Vec<String>,
    change: u64,
    written: Arc<Mutex<u64>>,
}

impl Snapshot {
    pub(crate) fn write(self) {
        // One at a time, and never an older state over a newer one.
        let mut written = self.written.lock().unwrap_or_else(|e| e.into_inner());
        if self.change <= *written {
            return;
        }
        let file = Writing {
            runs: self.items.iter().map(|p| &**p).collect(),
            batches: &self.batches,
            summary: &self.summary,
            stopped: &self.stopped,
        };
        let write = || -> std::io::Result<()> {
            std::fs::create_dir_all(self.path.parent().unwrap_or(Path::new(".")))?;
            graft_types::fs_util::write_atomic(&self.path, &serde_json::to_vec(&file)?)
        };
        match write() {
            Ok(()) => *written = self.change,
            Err(e) => tracing::warn!("the history of the runs was not written: {e}"),
        }
    }
}

impl History {
    /// Reads the file; a missing or unreadable one is an empty history.
    pub(crate) fn load(data_dir: Option<&Path>) -> Self {
        let dir = data_dir.map(|d| d.join("ui"));
        let path = dir.as_ref().map(|d| d.join("run-history.json"));
        let read = |path: &Path| std::fs::read(path).ok();
        let stored: Stored = match path.as_deref().and_then(read) {
            Some(text) => serde_json::from_slice(&text).unwrap_or_default(),
            None => {
                let old = dir.and_then(|d| read(&d.join("queue-history.json")));
                let runs = old.and_then(|t| serde_json::from_slice(&t).ok());
                Stored {
                    runs: runs.unwrap_or_default(),
                    ..Default::default()
                }
            }
        };
        Self {
            path,
            items: stored.runs.into_iter().map(Arc::new).collect(),
            batches: stored.batches,
            summary: stored.summary,
            stopped: stored.stopped,
            ..Default::default()
        }
    }

    /// Another number whenever something changed.
    pub(crate) fn changes(&self) -> u64 {
        self.changes
    }

    pub(crate) fn items(&self) -> &[Arc<Past>] {
        &self.items
    }

    /// The state to write, when something changed since the last writing.
    pub(crate) fn unwritten(&self) -> Option<Snapshot> {
        let written = *self.written.lock().unwrap_or_else(|e| e.into_inner());
        (self.changes > written)
            .then(|| Snapshot {
                path: self.path.clone().unwrap_or_default(),
                items: self.items.clone(),
                batches: self.batches.clone(),
                summary: self.summary.clone(),
                stopped: self.stopped.clone(),
                change: self.changes,
                written: self.written.clone(),
            })
            .filter(|s| !s.path.as_os_str().is_empty())
    }

    /// The runs of a batch get the batch the app gave them: a short run can end before the app's answer
    /// with the batch arrives. All of them in one pass over the history.
    pub(crate) fn tag(&mut self, mut tags: HashMap<&str, PastBatch>) {
        for run in &mut self.items {
            if tags.is_empty() {
                break;
            }
            #[cfg(test)]
            {
                self.looked += 1;
            }
            let batch = tags
                .remove(run.id.as_str())
                .filter(|batch| run.batch.as_ref() != Some(batch));
            if let Some(batch) = batch {
                Arc::make_mut(run).batch = Some(batch);
                self.changes += 1;
            }
        }
    }

    /// Adds a finished job at the front (replacing an entry of the same job).
    pub(crate) fn record(&mut self, past: Past) {
        self.items.retain(|p| p.id != past.id);
        self.items.insert(0, Arc::new(past));
        if let Some(old) = self.items.get_mut(KEEP_NODES) {
            compact(old);
        }
        while self.items.len() > KEEP_PAST {
            self.drop_one();
        }
        self.changes += 1;
    }

    /// The oldest run goes; of a batch the oldest that did not fail goes before the failed ones.
    fn drop_one(&mut self) {
        let Some(oldest) = self.items.last().cloned() else {
            return;
        };
        let key = oldest.batch.as_ref().map(|b| b.key.as_str());
        let same = |p: &Past| key.is_some() && p.batch.as_ref().map(|b| b.key.as_str()) == key;
        let at = self.items.iter().rposition(|p| same(p) && !p.failed());
        self.items.remove(at.unwrap_or(self.items.len() - 1));
        if !self.items.iter().any(|p| same(p)) {
            self.batches.retain(|b| Some(b.key.as_str()) != key);
        }
    }

    /// The key of a batch: the one it has, when it began in an earlier session (the engine's batches keep their number).
    pub(crate) fn key_of(&self, id: u64, session: u64) -> String {
        let end = format!("-{id}");
        let mut before = self.batches.iter().rev();
        let known = before.find(|b| id > u64::MAX / 2 && b.key.ends_with(&end));
        known.map_or_else(|| batch_key(id, session), |b| b.key.clone())
    }

    /// How long a run of this workflow usually takes, in milliseconds, and how much it saves: from its newest runs that
    /// ended well and computed something. None before there are three of them.
    pub(crate) fn usual(&self, work: u64) -> Option<(u64, u64)> {
        const ENOUGH: usize = 3;
        const NEWEST: usize = 20;
        let of = |p: &&Arc<Past>| {
            p.work == Some(work) && p.computed && p.status == "succeeded" && p.ms.is_some()
        };
        let runs: Vec<&Arc<Past>> = self.items.iter().filter(of).take(NEWEST).collect();
        if runs.len() < ENOUGH {
            return None;
        }
        let mut times: Vec<u64> = runs.iter().filter_map(|p| p.ms).collect();
        times.sort_unstable();
        let bytes = runs.iter().map(|p| p.bytes).sum::<u64>() / runs.len() as u64;
        Some((times[times.len() / 2], bytes))
    }

    /// The failed runs of a batch, the first one first.
    pub(crate) fn failed_of(&self, key: &str) -> Vec<JobId> {
        let of = |p: &&Arc<Past>| p.failed() && p.batch.as_ref().is_some_and(|b| b.key == key);
        let runs = self.items.iter().rev().filter(of);
        runs.map(|p| JobId(p.id.clone())).collect()
    }

    /// The name of a batch's workflow and what its listed runs took together, those that ended by themselves.
    pub(crate) fn took(&self, key: &str) -> (Option<String>, u64, u32) {
        let of = |p: &&Arc<Past>| {
            p.status != "cancelled" && p.batch.as_ref().is_some_and(|b| b.key == key)
        };
        let runs: Vec<&Arc<Past>> = self.items.iter().filter(of).collect();
        let ms = runs.iter().filter_map(|p| p.ms).sum();
        (runs.first().map(|p| p.title.clone()), ms, runs.len() as u32)
    }

    /// How the runs of a batch ended so far.
    pub(crate) fn put_batch(&mut self, batch: Batch) {
        match self.batches.iter_mut().rev().find(|b| b.key == batch.key) {
            Some(old) => *old = batch,
            None => self.batches.push(batch),
        }
        self.changes += 1;
    }

    /// A batch with its totals. A batch of a release that kept none is counted from the runs that are left.
    pub(crate) fn batch(&self, key: &str) -> Batch {
        if let Some(batch) = self.batches.iter().rev().find(|b| b.key == key) {
            return batch.clone();
        }
        let mut batch = Batch {
            key: key.to_owned(),
            ..Default::default()
        };
        let runs = self
            .items
            .iter()
            .filter_map(|p| Some((p, p.batch.as_ref()?)));
        for (past, of) in runs.filter(|(_, b)| b.key == key) {
            batch.total = of.total;
            batch.tally.add(match past.status.as_str() {
                "failed" => JobStatus::Failed,
                "cancelled" => JobStatus::Cancelled,
                _ => JobStatus::Succeeded,
            });
            batch.ms = Some(batch.ms.unwrap_or(0) + past.ms.unwrap_or(0));
        }
        batch
    }

    /// The failed run `id` can run again.
    pub(crate) fn set_again(&mut self, id: &JobId, again: KeptRun) {
        if let Some(run) = self.items.iter_mut().find(|p| p.id == id.0) {
            Arc::make_mut(run).again = Some(again);
            self.changes += 1;
        }
    }

    /// The names of the workflows its failed runs would run again.
    pub(crate) fn kept_requests(&self) -> BTreeSet<String> {
        let kept = self.items.iter().filter_map(|p| p.again.as_ref());
        kept.map(|k| k.request.clone()).collect()
    }

    /// Takes runs out: they were queued again as the same runs of their batch.
    pub(crate) fn remove(&mut self, ids: &[JobId]) {
        let back: HashSet<&str> = ids.iter().map(|id| id.0.as_str()).collect();
        self.items.retain(|p| !back.contains(p.id.as_str()));
        self.stopped.retain(|id| !back.contains(id.as_str()));
        if let Some(summary) = &mut self.summary {
            let left = summary.tally.cancelled.saturating_sub(back.len() as u32);
            summary.tally.cancelled = left;
        }
        self.changes += 1;
    }

    pub(crate) fn summary(&self) -> Option<&Summary> {
        self.summary.as_ref()
    }

    /// The queue ran dry: what it came to stays until it is opened. One run alone is seen on the canvas.
    pub(crate) fn summarize(&mut self, done: &Drained) {
        if done.tally.done() > 1 {
            self.summary.get_or_insert_default().add(done);
            self.changes += 1;
        }
    }

    pub(crate) fn summary_seen(&mut self) -> Option<Summary> {
        let seen = self.summary.take();
        self.changes += u64::from(seen.is_some());
        seen
    }

    /// Empties the history.
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.batches.clear();
        self.stopped.clear();
        self.summary = None;
        self.changes += 1;
    }

    /// A run was stopped before it began.
    pub(crate) fn stopped(&mut self, id: &JobId) {
        self.stopped.push(id.0.clone());
        let over = self.stopped.len().saturating_sub(KEEP_PAST);
        self.stopped.drain(..over);
        self.changes += 1;
    }

    /// How many of these runs failed and how many were stopped, as far as it is known.
    pub(crate) fn ends_of(&self, jobs: &[String]) -> Tally {
        let of: HashSet<&str> = jobs.iter().map(String::as_str).collect();
        let mut tally = Tally::default();
        for past in self.items.iter().filter(|p| of.contains(p.id.as_str())) {
            tally.add(match past.status.as_str() {
                "failed" => JobStatus::Failed,
                "cancelled" => JobStatus::Cancelled,
                _ => JobStatus::Succeeded,
            });
        }
        let stopped = self.stopped.iter().filter(|id| of.contains(id.as_str()));
        tally.cancelled += stopped.count() as u32;
        tally
    }

    pub(crate) fn find(&self, id: &str) -> Option<&Past> {
        self.items.iter().find(|p| p.id == id).map(|p| &**p)
    }
}

/// An older run keeps the node that failed, for its name, and the end of its error.
fn compact(run: &mut Arc<Past>) {
    let failed = run.failed_node.clone();
    let long = (run.detail.as_ref()).is_some_and(|d| d.len() > KEEP_OLD_DETAIL);
    if run.nodes.iter().any(|n| Some(&n.node) != failed.as_ref()) || long {
        let run = Arc::make_mut(run);
        run.nodes.retain(|n| Some(&n.node) == failed.as_ref());
        run.detail = run.detail.as_deref().map(|d| tail_of(d, KEEP_OLD_DETAIL));
    }
}

/// The values a run was given, in words.
pub(crate) fn given(values: &BTreeMap<String, serde_json::Value>) -> Option<String> {
    let port = |_: &str, port: &str| crate::display::port(port, None);
    (!values.is_empty()).then(|| crate::assistant::given(values, port))
}

/// "40 s", "12 min", "6 h 40 min": a time as people say it.
pub(crate) fn span(ms: u64) -> String {
    let minutes = (ms + 30_000) / 60_000;
    match ms {
        0..=59_499 => format!("{} s", ms.div_ceil(1000)),
        _ if minutes < 60 => format!("{minutes} min"),
        _ if minutes % 60 == 0 => format!("{} h", minutes / 60),
        _ => format!("{} h {} min", minutes / 60, minutes % 60),
    }
}

/// "1 run", "300 runs".
pub(crate) fn runs_text(count: usize) -> String {
    match count {
        1 => "1 run".to_owned(),
        n => format!("{n} runs"),
    }
}

/// "100 done, 67 failed, 133 cancelled": the kinds there are, a kind of end without runs left out.
pub(crate) fn tally_text(tally: Tally) -> String {
    let parts = [
        (tally.ok, "done"),
        (tally.failed, "failed"),
        (tally.cancelled, "cancelled"),
    ];
    let said = parts.iter().filter(|(n, _)| *n > 0);
    said.map(|(n, what)| format!("{n} {what}"))
        .collect::<Vec<_>>()
        .join(", ")
}

/// The waiting jobs in the order the engine takes them.
pub(crate) fn waiting(engine: Option<&Arc<LocalEngine>>) -> Vec<JobId> {
    engine.map(|e| e.runtime().queued()).unwrap_or_default()
}

/// Puts waiting jobs at the front of the queue, in the order given.
pub(crate) fn run_first(engine: Option<&Arc<LocalEngine>>, jobs: &[JobId]) {
    if let Some(e) = engine {
        e.runtime().run_first(jobs);
    }
}

/// The graph a job ran: what Graft kept of the run; of one of an older version, the details file beside an output.
fn graph_kept(
    records: Option<&graft_engine::Records>,
    job: &JobId,
    outputs: &[PathBuf],
) -> Option<String> {
    let graph = |text: String| {
        let mut all: serde_json::Value = serde_json::from_str(&text).ok()?;
        (all.get("job")?.as_str()? == job.0).then(|| all["graph"].take().to_string())
    };
    let beside = || {
        let mut files = outputs
            .iter()
            .map(|p| graft_engine::manifest::sidecar_path(p));
        files.find_map(|p| std::fs::read_to_string(p).ok().and_then(graph))
    };
    let kept = records.and_then(|r| r.of_run(&job.0));
    kept.and_then(graph).or_else(beside)
}

/// Opens the workflow a job ran as a new tab: the resolved graph of this session's run, else the
/// graph embedded in one of the PNGs it saved, else what Graft kept of its outputs, else a graph file it saved. False when there is none.
pub(crate) fn recall(
    canvas: &Entity<CanvasView>,
    engine: Option<&Arc<LocalEngine>>,
    job: &JobId,
    outputs: &[PathBuf],
    cx: &mut App,
) -> bool {
    let from_manifest = engine
        .and_then(|e| e.runtime().manifest(job))
        .map(|m| m.graph.to_string());
    let from_png = || {
        outputs
            .iter()
            .find_map(|p| graft_engine::png_meta::graph_from_png(p).ok().flatten())
    };
    let records = engine.map(|e| e.records().as_ref());
    let from_record = || graph_kept(records, job, outputs);
    let doc = from_manifest
        .into_iter()
        .chain(from_png())
        .chain(std::iter::once_with(from_record).flatten())
        .find_map(|text| graft_graph::GraphDoc::load(&text).ok());
    if let Some(doc) = doc {
        canvas.update(cx, |c, cx| c.open_workflow(doc, None, cx));
        return true;
    }
    let file = outputs
        .iter()
        .find(|p| graft_types::docfile::is_workflow_file(p) && p.exists());
    match file {
        Some(p) => canvas.update(cx, |c, cx| c.open_workflow_path(p.clone(), cx)),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    // gpui_kit::* brings gpui's own `test` attribute through `super::*`, which recurses; ask for the std one.
    use core::prelude::v1::test;

    /// A clip's workflow opens again from Graft's record, or from the details file an older version left; never from that of
    /// another run.
    #[test]
    fn a_runs_workflow_comes_from_the_record_or_the_details_file() {
        let t = crate::viewer::made_up::Made::new("recall");
        let run = JobId("j1".into());
        let outputs = [t.film.clone()];
        let graph = |r| graph_kept(Some(r), &run, &outputs);
        assert_eq!(graph(&t.records), None);
        t.beside();
        assert!(graph(&t.records).unwrap().contains("a red kettle"));
        assert_eq!(
            graph_kept(Some(&t.records), &JobId("j2".into()), &outputs),
            None
        );
        t.only_kept();
        assert!(graph(&t.records).unwrap().contains("a red kettle"));
    }

    /// Test 12: a time is said from the third run that computed something, and only from runs of the same workflow.
    #[test]
    fn three_runs_that_computed_something_make_an_estimate() {
        let mut history = History::default();
        let mut add = |id: &str, work: u64, computed: bool, ms: u64| {
            history.record(Past {
                work: Some(work),
                computed,
                ms: Some(ms),
                bytes: 100,
                ..past(id)
            });
            history.usual(1)
        };
        assert_eq!(add("a", 1, true, 9_000), None);
        assert_eq!(add("b", 1, true, 1_000), None);
        assert_eq!(add("cached", 1, false, 2), None);
        assert_eq!(add("other", 2, true, 50), None);
        assert_eq!(add("c", 1, true, 10_000), Some((9_000, 100)));
        assert_eq!(add("cached too", 1, false, 2), Some((9_000, 100)));
    }

    fn past(id: &str) -> Past {
        Past {
            id: id.into(),
            title: "t".into(),
            status: "succeeded".into(),
            finished: 1,
            ..Default::default()
        }
    }

    #[test]
    fn a_history_of_an_earlier_release_still_opens() {
        let old = r#"[{"id":"a","title":"Portrait","status":"failed","finished":5,"ms":1200,"error":"no","outputs":["a.png"]}]"#;
        let items: Vec<Past> = serde_json::from_str(old).expect("the old file");
        assert_eq!(items[0].error.as_deref(), Some("no"));
        assert_eq!(items[0].given(), None);
        // The values a run was given come back with it.
        let mut with = items[0].clone();
        with.values = [("n_base:steps".to_owned(), serde_json::json!(20))].into();
        let kept = serde_json::to_string(&with).expect("written");
        let back: Past = serde_json::from_str(&kept).expect("read");
        assert_eq!(back.given().as_deref(), Some("Steps 20"));
        assert!(items[0].nodes.is_empty() && items[0].batch.is_none());
    }

    #[test]
    fn days_are_named_by_the_local_calendar() {
        let zone = TimeZone::UTC;
        let noon = 1_781_568_000 + 12 * 3600; // 2026-06-16
        let hour = 3600;
        assert_eq!(day(noon - 11 * hour, noon, &zone), "Today");
        assert_eq!(day(noon - 13 * hour, noon, &zone), "Yesterday");
        assert_eq!(day(noon - 48 * hour, noon, &zone), "Sun 14 Jun");
        assert_eq!(day(noon - 365 * 24 * hour, noon, &zone), "Mon 16 Jun 2025");
        // Ten hours ahead, the same two moments are on two other days.
        let east = TimeZone::fixed(jiff::tz::offset(14));
        assert_eq!(day(noon - 3 * hour, noon, &east), "Yesterday");
    }

    #[test]
    fn a_long_traceback_keeps_its_end() {
        let text = format!("{}ValueError: é", "é".repeat(KEEP_DETAIL));
        let kept = tail(&text);
        assert!(kept.len() <= KEEP_DETAIL && kept.ends_with("ValueError: é"));
    }

    fn dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("graft-queue-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn history_round_trips_and_is_bounded() {
        let dir = dir("bounded");
        let mut h = History::load(Some(&dir));
        for i in 0..KEEP_PAST + 5 {
            h.record(past(&i.to_string()));
        }
        h.record(past("7"));
        h.unwritten().expect("a change to write").write();
        assert!(h.unwritten().is_none(), "nothing new");
        let again = History::load(Some(&dir));
        assert_eq!(again.items().len(), KEEP_PAST);
        assert_eq!(again.items()[0].id, "7");
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn of_batch(index: u32, key: &str, status: &str) -> Past {
        Past {
            status: status.into(),
            nodes: vec![PastNode::default()],
            batch: Some(PastBatch {
                key: key.into(),
                index,
                total: Some(9999),
            }),
            ..past(&format!("{key}{index}"))
        }
    }

    #[test]
    fn a_large_batch_keeps_its_failures_and_its_totals() {
        let mut h = History::default();
        h.record(past("before"));
        for i in 1..=9999 {
            let bad = i % 40 == 0;
            h.record(of_batch(i, "b", if bad { "failed" } else { "succeeded" }));
        }
        h.put_batch(Batch {
            key: "b".into(),
            total: Some(9999),
            tally: Tally {
                ok: 9750,
                failed: 249,
                cancelled: 0,
            },
            ms: Some(5),
        });
        assert_eq!(h.items().len(), KEEP_PAST);
        assert_eq!(h.items().iter().filter(|p| p.failed()).count(), 249);
        assert_eq!(h.items().last().unwrap().id, "b40", "the first failure");
        assert_eq!(h.batch("b").tally.ok, 9750, "more than are listed");
        // Only the newest runs keep their timelines.
        let timed = h.items().iter().filter(|p| !p.nodes.is_empty()).count();
        assert_eq!(timed, KEEP_NODES);
        // Two batches of the night before are all there after a batch of 300.
        for i in 1..=300 {
            h.record(of_batch(i, "c", "succeeded"));
        }
        assert_eq!(h.items().iter().filter(|p| p.failed()).count(), 249);
    }

    #[test]
    fn a_batch_of_an_earlier_release_is_counted_from_its_runs() {
        let dir = dir("old");
        std::fs::create_dir_all(dir.join("ui")).unwrap();
        let runs = [
            of_batch(1, "b", "failed"),
            of_batch(2, "b", "cancelled"),
            of_batch(3, "b", "succeeded"),
        ];
        let old = serde_json::to_string(&runs).unwrap();
        std::fs::write(dir.join("ui/queue-history.json"), &old).unwrap();
        let mut h = History::load(Some(&dir));
        let tally = h.batch("b").tally;
        assert_eq!((tally.ok, tally.failed, tally.cancelled), (1, 1, 1));
        assert_eq!(tally_text(tally), "1 done, 1 failed, 1 cancelled");
        h.clear();
        h.unwritten().unwrap().write();
        assert!(History::load(Some(&dir)).items().is_empty());
        let kept = std::fs::read_to_string(dir.join("ui/queue-history.json")).unwrap();
        assert_eq!(kept, old, "the earlier release still finds its own file");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_older_state_is_never_written_over_a_newer_one() {
        let dir = dir("order");
        let mut h = History::load(Some(&dir));
        h.record(past("a"));
        let first = h.unwritten().unwrap();
        h.record(past("b"));
        h.unwritten().unwrap().write();
        first.write();
        assert_eq!(History::load(Some(&dir)).items().len(), 2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn times_are_said_in_words() {
        let said = [400, 40_000, 59_900, 720_000, 3_600_000, 24_000_000].map(span);
        assert_eq!(
            said,
            ["1 s", "40 s", "1 min", "12 min", "1 h", "6 h 40 min"]
        );
    }
}

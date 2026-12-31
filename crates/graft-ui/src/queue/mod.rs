//! The queue (lane UIQ): moving waiting jobs (run next, earlier, later, remove), opening a job's
//! workflow in a new tab, and the history of finished jobs kept between sessions. The panel itself
//! is `runs::QueuePanel`, which calls into this module.
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use jiff::{Timestamp, ZonedDateTime, tz::TimeZone};

use gpui_kit::*;
use graft_core::LocalEngine;
use graft_engine::{JobId, JobStatus, NodeRunState, OutputKind, OutputRecord};
use serde::{Deserialize, Serialize};

use crate::canvas::CanvasView;
use crate::mounts::Section;
use crate::runs::{BatchTag, JobRun, running_words};

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// Finished jobs kept in the history file; the oldest drop off.
const KEEP_PAST: usize = 200;
/// How much of an error's details the history keeps (its end, where a Python traceback names the error).
const KEEP_DETAIL: usize = 4000;

/// One node of a job, for the timeline: what it did and when, in milliseconds from the job's start.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct PastNode {
    /// The node path as the engine names it, and the name its card had.
    pub node: String,
    pub title: String,
    /// `done`, `cached`, `failed`, `cancelled`, `not run`, `queued` or what a running node does now.
    pub state: String,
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

impl PastBatch {
    pub(crate) fn new(tag: BatchTag, session: u64) -> Self {
        Self {
            key: format!("{session}-{}", tag.id),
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
                state: node_state(&n.state),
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
            outputs: files(OutputKind::Saved),
            previews: files(OutputKind::Preview),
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
    let mut from = text.len().saturating_sub(KEEP_DETAIL);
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

/// The history file (`<data_dir>/ui/queue-history.json`), newest first.
#[derive(Debug, Default)]
pub(crate) struct History {
    path: Option<PathBuf>,
    items: Vec<Past>,
}

impl History {
    /// Reads the file; a missing or unreadable one is an empty history.
    pub(crate) fn load(data_dir: Option<&Path>) -> Self {
        let path = data_dir.map(|d| d.join("ui").join("queue-history.json"));
        let items = path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        Self { path, items }
    }

    pub(crate) fn items(&self) -> &[Past] {
        &self.items
    }

    /// The runs of a batch get the batch the app gave them: a short run can end before the app's answer
    /// with the batch arrives.
    pub(crate) fn tag(&mut self, id: &JobId, batch: PastBatch) {
        if let Some(past) = self.items.iter_mut().find(|p| p.id == id.0) {
            past.batch = Some(batch);
        }
    }

    /// Adds a finished job at the front (replacing an entry of the same job) and writes the file.
    pub(crate) fn record(&mut self, past: Past) {
        self.items.retain(|p| p.id != past.id);
        self.items.insert(0, past);
        self.items.truncate(KEEP_PAST);
        self.save();
    }

    /// Empties the history and writes the file.
    pub(crate) fn clear(&mut self) {
        self.items.clear();
        self.save();
    }

    pub(crate) fn find(&self, id: &str) -> Option<&Past> {
        self.items.iter().find(|p| p.id == id)
    }

    fn save(&self) {
        let Some(path) = &self.path else { return };
        let Ok(text) = serde_json::to_string(&self.items) else {
            return;
        };
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let tmp = path.with_extension("json.tmp");
        let written = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, path));
        if written.is_err() {
            // A full disk: the file before stays, and no part of a new one is left.
            let _ = std::fs::remove_file(&tmp);
        }
    }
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

/// Takes a waiting job out of the queue (it ends as cancelled).
pub(crate) fn remove_job(engine: Option<&Arc<LocalEngine>>, job: &JobId) {
    if let Some(e) = engine {
        e.runtime().cancel(job);
    }
}

/// Opens the workflow a job ran as a new tab: the resolved graph of this session's run, else the
/// graph embedded in one of the PNGs it saved, else a graph file it saved. False when there is none.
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
    let doc = from_manifest
        .into_iter()
        .chain(from_png())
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

    #[test]
    fn history_round_trips_and_is_bounded() {
        let dir = std::env::temp_dir().join(format!("graft-queue-{}", std::process::id()));
        let mut h = History::load(Some(&dir));
        for i in 0..KEEP_PAST + 5 {
            h.record(past(&i.to_string()));
        }
        h.record(past("3"));
        let again = History::load(Some(&dir));
        assert_eq!(again.items().len(), KEEP_PAST);
        assert_eq!(again.items()[0].id, "3");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

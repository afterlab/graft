//! The queue (lane UIQ): moving waiting jobs (run next, earlier, later, remove), recalling a job's
//! workflow into a new tab, and the history of finished jobs kept between sessions. The panel itself
//! is `runs::QueuePanel`, which calls into this module.
//!
//! Mounts: `install` runs once at start-up and `menu_items` adds rows to the menu named by the
//! section (`crate::mounts`).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gpui_kit::*;
use graft_core::LocalEngine;
use graft_engine::{JobId, JobStatus, OutputKind, OutputRecord, QueueMove};
use serde::{Deserialize, Serialize};

use crate::canvas::CanvasView;
use crate::mounts::Section;

pub(crate) fn install(_cx: &mut App) {}

pub(crate) fn menu_items(_section: Section) -> Vec<MenuItem> {
    Vec::new()
}

/// Finished jobs kept in the history file; the oldest drop off.
const KEEP_PAST: usize = 200;

/// One finished job as the history file keeps it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct Past {
    pub id: String,
    pub title: String,
    /// `succeeded`, `failed` or `cancelled`.
    pub status: String,
    /// Seconds since the Unix epoch when it ended.
    pub finished: u64,
    pub ms: Option<u64>,
    pub error: Option<String>,
    /// The files it saved (previews are not kept).
    pub outputs: Vec<PathBuf>,
}

impl Past {
    pub(crate) fn new(
        id: &JobId,
        title: &str,
        status: JobStatus,
        ms: Option<u64>,
        error: Option<String>,
        outputs: &[OutputRecord],
    ) -> Self {
        let status = match status {
            JobStatus::Succeeded => "succeeded",
            JobStatus::Cancelled => "cancelled",
            _ => "failed",
        };
        Self {
            id: id.0.clone(),
            title: title.to_owned(),
            status: status.to_owned(),
            finished: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
            ms,
            error,
            outputs: outputs
                .iter()
                .filter(|o| o.kind == OutputKind::Saved)
                .map(|o| o.path.clone())
                .collect(),
        }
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
        if std::fs::write(&tmp, text).is_ok() {
            let _ = std::fs::rename(&tmp, path);
        }
    }
}

/// The waiting jobs in the order the engine takes them.
pub(crate) fn waiting(engine: Option<&Arc<LocalEngine>>) -> Vec<JobId> {
    engine.map(|e| e.runtime().queued()).unwrap_or_default()
}

/// Moves a waiting job; false when it already left the queue or is at that end.
pub(crate) fn move_job(engine: Option<&Arc<LocalEngine>>, job: &JobId, to: QueueMove) -> bool {
    engine.is_some_and(|e| e.runtime().move_queued(job, to))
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
            ms: None,
            error: None,
            outputs: Vec::new(),
        }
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

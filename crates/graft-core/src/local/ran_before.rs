//! The workflows an earlier Graft ran on this PC are made here ([`crate::PublishTrust`]), also those that are not recent any
//! more. Its records say which they were: what made each output, the requests of runs that can be made again, and the
//! counted seeds. They are read once, beside the start; what was opened meanwhile is decided when they are read.

use super::LocalEngine;
use crate::EngineEvent;
use graft_engine::workflow_of;
use serde::Deserialize;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

/// The end of the name of a details file beside an output.
const BESIDE: &str = ".graft-manifest.json";
/// The most entries of the output folders that are looked at.
const ENTRIES: usize = 500_000;

#[derive(Default, Deserialize)]
struct History {
    #[serde(default)]
    runs: Vec<Ended>,
}

#[derive(Deserialize)]
struct Ended {
    #[serde(default)]
    outputs: Vec<PathBuf>,
}

/// The file was written no later than `until`: by an earlier Graft.
fn before(file: &Path, until: SystemTime) -> bool {
    let written = fs::metadata(file).and_then(|m| m.modified());
    written.is_ok_and(|at| at <= until)
}

fn in_file(file: &Path, until: SystemTime) -> Option<String> {
    before(file, until).then(|| workflow_of(fs::File::open(file).ok()?))?
}

/// The files directly in a folder.
fn listed(dir: &Path) -> impl Iterator<Item = PathBuf> {
    let entries = fs::read_dir(dir).into_iter().flatten().flatten();
    entries.map(|e| e.path())
}

/// The details files of older versions in these folders and what lies in them; links are not followed.
fn beside_outputs(folders: Vec<PathBuf>) -> BTreeSet<PathBuf> {
    let (mut open, mut seen, mut count) = (folders, BTreeSet::new(), 0);
    let mut out = BTreeSet::new();
    while let Some(dir) = open.pop() {
        if !seen.insert(dir.clone()) {
            continue;
        }
        for entry in fs::read_dir(&dir).into_iter().flatten().flatten() {
            count += 1;
            if count > ENTRIES {
                return out;
            }
            match entry.file_type() {
                Ok(kind) if kind.is_dir() => open.push(entry.path()),
                Ok(_) if entry.file_name().to_string_lossy().ends_with(BESIDE) => {
                    out.insert(entry.path());
                }
                _ => {}
            }
        }
    }
    out
}

impl LocalEngine {
    /// The first start of 0.1.7: reads the records of the runs before it, on a thread of its own.
    pub(super) fn take_runs(&self) {
        let trust = self.publish_trust();
        let Some(until) = trust.wants_runs() else {
            return;
        };
        let (me, records) = (self.me.clone(), self.records().clone());
        let (data, ui) = (self.config.data_dir.clone(), self.config.ui_folder());
        let mut folders = crate::save_folders::remembered(&ui);
        folders.push(self.outputs_folder());
        std::thread::spawn(move || {
            let tell = |ids: BTreeSet<String>, last: bool| {
                let turned = trust.take_runs(&ids, last);
                if !turned.is_empty()
                    && let Some(engine) = me.upgrade()
                {
                    engine.made_here_after_all(&turned);
                }
            };
            let seeds = data.join("seed-state.json");
            let seeds = before(&seeds, until).then(|| fs::read(&seeds).unwrap_or_default());
            let seeds: BTreeMap<String, Value> =
                serde_json::from_slice(&seeds.unwrap_or_default()).unwrap_or_default();
            let mut ids: BTreeSet<String> = seeds.into_keys().collect();
            for dir in ["runs-again", "open-runs"] {
                ids.extend(listed(&ui.join(dir)).filter_map(|file| in_file(&file, until)));
            }
            ids.extend(records.workflows(until));
            tell(ids, false);
            // The outputs may lie on a slow drive: what Graft's own folder says does not wait for them.
            let history = fs::read(ui.join("run-history.json")).unwrap_or_default();
            let history: History = serde_json::from_slice(&history).unwrap_or_default();
            let mut files = beside_outputs(folders);
            let outputs = history.runs.iter().flat_map(|r| &r.outputs);
            files.extend(outputs.map(|o| graft_engine::manifest::sidecar_path(o)));
            tell(
                (files.iter().filter_map(|f| in_file(f, until))).collect(),
                true,
            );
        });
    }

    /// These workflows counted as from elsewhere until the records were read: the open ones read their files now.
    fn made_here_after_all(self: &Arc<Self>, ids: &BTreeSet<String>) {
        let docs: Vec<crate::DocId> = {
            let t = crate::util::lock(&self.docs);
            let of = t.docs.iter();
            of.filter(|(_, e)| ids.contains(&e.session.snapshot().id))
                .map(|(doc, _)| doc.clone())
                .collect()
        };
        for doc in &docs {
            self.reach_of(doc);
        }
        if !docs.is_empty() {
            // The window looks at its workflows again.
            self.hub.publish(EngineEvent::ModelsChanged);
        }
    }
}

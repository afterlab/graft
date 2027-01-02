//! Workflows beside each other: copies, files of other programs, what is different.

use super::{LocalEngine, docs::DocEntry, docs::read_graph};
use crate::{
    CompareWith, Compared, CoreError, DocId, DocSource, Importer, OpenedFile, Result,
    SavedWorkflow,
    util::{io_err, lock, other},
};
use graft_graph::{Changes, GraphDoc, Input, Scope};
use graft_types::{NodeId, docfile};
use serde_json::Value;
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::Arc,
    time::SystemTime,
};

/// A ComfyUI workflow is not larger than this (the app's importer reads no more).
const COMFY_MAX: u64 = 32 << 20;
/// No more files and folders than this are looked at below the workflows folder.
const WALK_MAX: usize = 50_000;

/// The name the tab of a document shows: its file's, else its title.
fn tab_name(entry: &DocEntry) -> String {
    let path = entry.session.path();
    let own = path.filter(|p| !crate::templates::is_shipped(p));
    own.and_then(docfile::stem).unwrap_or_else(|| entry.title())
}

impl LocalEngine {
    /// The app reads the workflows of other programs. Each call wraps the one before, so every window gets its turn.
    pub fn set_importer(&self, importer: Importer) {
        let mut slot = lock(&self.importer);
        let before = slot.take();
        *slot = Some(match before {
            None => importer,
            Some(before) => Arc::new(move |path: PathBuf| {
                let (mine, before) = (importer.clone(), before.clone());
                Box::pin(async move {
                    match mine(path.clone()).await {
                        Some(done) => Some(done),
                        None => before(path).await,
                    }
                })
            }),
        });
    }

    /// [`crate::EngineApi::open_workflow`]: what [`DocSource::Path`] opens, and files only the app can read.
    pub(super) async fn open_file(&self, path: PathBuf) -> Result<OpenedFile> {
        let path = std::path::absolute(&path).map_err(|e| io_err(path.display(), e))?;
        let why = match self.open(DocSource::Path { path: path.clone() }) {
            Ok(doc) => {
                return Ok(OpenedFile {
                    doc,
                    left_out: Vec::new(),
                });
            }
            Err(why) => why,
        };
        if !path.is_file() {
            return Err(why);
        }
        let importer = lock(&self.importer).clone();
        let found = match importer {
            Some(importer) => importer(path.clone()).await,
            None => None,
        };
        match found {
            Some(Ok(found)) => {
                self.arrived_from(&found.graph, &path);
                let (mut session, _) = self.new_session(found.graph);
                // It is in no file of ours.
                session.mark_unsaved();
                Ok(OpenedFile {
                    doc: self.insert_doc(session),
                    left_out: found.left_out,
                })
            }
            Some(Err(why)) => Err(other(format!("{}: {why}", path.display()))),
            None if is_comfy(&path) => Err(other(format!(
                "{} is a workflow of ComfyUI, which only the open Graft app can take over: open Graft and try again",
                path.display()
            ))),
            None => Err(why),
        }
    }

    /// [`crate::EngineApi::copy_document`]
    pub(super) fn copied(&self, doc: &DocId) -> Result<DocId> {
        let (graph, dir, title) = {
            let table = lock(&self.docs);
            let entry = (table.docs.get(doc))
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })?;
            let taken: HashSet<String> = table.docs.values().map(tab_name).collect();
            (
                entry.session.snapshot(),
                entry
                    .session
                    .path()
                    .and_then(|p| p.parent())
                    .map(PathBuf::from),
                docfile::copy_title(&tab_name(entry), |t| taken.contains(t)),
            )
        };
        let id = graph.id.clone();
        let mut graph = (*graph).clone().with_new_id();
        graph.meta.title = title;
        self.reach_of(doc);
        self.publish_trust().copied(&id, &graph, dir.as_deref());
        if let Some(dir) = dir {
            self.in_full(&mut graph, &dir);
        }
        let (mut session, _) = self.new_session(graph);
        session.mark_unsaved();
        let id = DocId(crate::util::short_id('d'));
        let mut entry = DocEntry::new(session);
        entry.copy_of = Some(doc.clone());
        self.insert_entry(id.clone(), entry);
        Ok(id)
    }

    /// The open document this one was made a copy of: its tab goes beside that one.
    pub fn copied_from(&self, doc: &DocId) -> Option<DocId> {
        let table = lock(&self.docs);
        let from = table.docs.get(doc)?.copy_of.clone()?;
        table.docs.contains_key(&from).then_some(from)
    }

    fn in_full(&self, graph: &mut GraphDoc, dir: &Path) {
        graft_graph::name_inputs_in_full(graph, dir, &*self.specs(), &*self.model_types());
    }

    /// [`crate::EngineApi::compare_document`]
    pub(super) fn compare(&self, doc: &DocId, with: CompareWith) -> Result<Compared> {
        let state = |doc: &DocId| {
            let of = |s: &mut graft_graph::Session| {
                (s.revision(), (*s.snapshot()).clone(), s.path().cloned())
            };
            self.with_session(doc, of)
                .ok_or_else(|| CoreError::UnknownDocument { doc: doc.clone() })
        };
        let (revision, mut is, path) = state(doc)?;
        let saved = with == CompareWith::Saved;
        let (mut was, was_path) = match with {
            CompareWith::Doc { doc } => {
                let (_, graph, path) = state(&doc)?;
                (graph, path)
            }
            CompareWith::File { path } => (self.graph_in(&path)?, Some(path)),
            CompareWith::Saved => {
                let path = path.clone().ok_or_else(|| {
                    other("this workflow has no file yet, so there is nothing saved to compare it with")
                })?;
                (self.graph_in(&path)?, Some(path))
            }
        };
        // What a save writes down beside the workflow is no change of it.
        was.requires = is.requires.clone();
        was.drop_unused_assets();
        is.drop_unused_assets();
        if saved && (is.meta.title.is_empty() || is.meta.title.starts_with("Untitled")) {
            was.meta.title = is.meta.title.clone();
        }
        let dir =
            |path: &Option<PathBuf>| path.as_deref().and_then(Path::parent).map(PathBuf::from);
        let (was_dir, is_dir) = (dir(&was_path), dir(&path));
        if was_dir != is_dir {
            for (graph, dir) in [(&mut was, was_dir), (&mut is, is_dir)] {
                if let Some(dir) = dir {
                    self.in_full(graph, &dir);
                }
            }
        }
        same_files(&mut was, &is);
        Ok(Compared {
            revision,
            changes: Changes::between(&was, &is),
        })
    }

    /// The workflow in a file as it would be open.
    fn graph_in(&self, path: &Path) -> Result<GraphDoc> {
        if crate::bundle::is_zip(path) {
            return Err(other(format!(
                "{} is packed: open it first, then compare the two documents",
                path.display()
            )));
        }
        let graph = match super::docs::is_png(path) {
            true => super::docs::graph_of_png(self.runtime.records(), path)?,
            false => read_graph(path).map_err(|e| match is_comfy(path) {
                true => other(format!(
                    "{} is a workflow of ComfyUI: open it first, then compare the two documents",
                    path.display()
                )),
                false => e,
            })?,
        };
        Ok((*self.new_session(graph).0.snapshot()).clone())
    }
}

/// [`crate::EngineApi::list_workflows`]: every workflow in `dir` and the folders below it, as the Workflows panel has them:
/// without hidden ones, folders behind links, and the outputs of a project.
pub(super) fn saved_in(dir: PathBuf) -> Vec<SavedWorkflow> {
    let (mut open, mut files, mut seen) = (vec![dir], Vec::new(), 0);
    while let Some(dir) = open.pop() {
        let project = dir.join(crate::project::FILE).is_file();
        for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
            seen += 1;
            let name = e.file_name();
            let outputs = project && name == crate::project::OUTPUTS;
            if name.to_string_lossy().starts_with('.') || outputs {
                continue;
            }
            let path = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) {
                open.push(path);
            } else if docfile::is_workflow_file(&path)
                && let Ok(meta) = std::fs::metadata(&path)
                && meta.is_file()
            {
                let at = meta.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                files.push((at, path));
            }
        }
        if seen > WALK_MAX {
            tracing::warn!(
                "{} holds too many files: not all were listed",
                dir.display()
            );
            break;
        }
    }
    files.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let row = |(at, path): (SystemTime, PathBuf)| SavedWorkflow {
        title: docfile::stem(&path).unwrap_or_default(),
        modified: graft_types::fs_util::rfc3339(at),
        path,
    };
    files.into_iter().map(row).collect()
}

/// A file that holds one file or model in two ways of writing it (from another folder, with the hash and the sources a save
/// adds) holds the same: `was` gets what `is` says.
fn same_files(was: &mut GraphDoc, is: &GraphDoc) {
    let places: Vec<(Scope, NodeId)> = (was.scopes())
        .flat_map(|scope| {
            let ids = was.scope_nodes(&scope).into_iter().flat_map(|n| n.keys());
            let ids: Vec<NodeId> = ids.cloned().collect();
            ids.into_iter().map(move |id| (scope.clone(), id))
        })
        .collect();
    for (scope, id) in places {
        let (Some(node), Some(now)) = (was.node_mut(&scope, &id), is.node(&scope, &id)) else {
            continue;
        };
        for (port, input) in &mut node.inputs {
            if let Input::Const { value } = input
                && let Some(Input::Const { value: now }) = now.inputs.get(port)
            {
                same_things(value, now);
            }
        }
    }
    for (name, asset) in &mut was.assets {
        let Some(now) = is.assets.get(name) else {
            continue;
        };
        for (file, now) in asset.files.iter_mut().zip(&now.files) {
            if file.sha256 == now.sha256 {
                file.path.clone_from(&now.path);
            }
        }
    }
}

fn same_things(was: &mut Value, is: &Value) {
    match (was, is) {
        (Value::Array(was), Value::Array(is)) => {
            was.iter_mut().zip(is).for_each(|(a, b)| same_things(a, b));
        }
        (Value::Object(was), Value::Object(is)) => {
            let sha = |v: &serde_json::Map<String, Value>| v.get("sha256").cloned();
            let (a, b) = (sha(was), sha(is));
            let (known, known_equal) = (a.is_some() && b.is_some(), a == b);
            let file = was.contains_key("path") && is.contains_key("path");
            let model = was.contains_key("name") && was.contains_key("kind");
            let plain = |v: &serde_json::Map<String, Value>| {
                let mut v = v.clone();
                for key in ["sha256", "size", "sources"] {
                    v.remove(key);
                }
                v
            };
            let same = match (file, model) {
                (true, _) => {
                    (known && known_equal) || (!known && was.get("path") == is.get("path"))
                }
                (_, true) => (!known || known_equal) && plain(was) == plain(is),
                _ => {
                    for (key, value) in was.iter_mut() {
                        if let Some(now) = is.get(key) {
                            same_things(value, now);
                        }
                    }
                    return;
                }
            };
            if same {
                was.clone_from(is);
            }
        }
        _ => {}
    }
}

/// Whether the file is a workflow of ComfyUI, as the editor saves it or as its API takes it. Only for what a refusal says.
fn is_comfy(path: &Path) -> bool {
    if !std::fs::metadata(path).is_ok_and(|m| m.len() <= COMFY_MAX) {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(Value::Object(all)) = serde_json::from_str(text.trim_start_matches('\u{feff}')) else {
        return false;
    };
    let drawn = all.get("nodes").is_some_and(Value::is_array) && all.contains_key("links");
    let api = || !all.is_empty() && all.values().all(|n| n.get("class_type").is_some());
    !all.contains_key("format") && (drawn || api())
}

#[cfg(test)]
#[path = "tabs_tests.rs"]
mod tests;

//! What an edit or a run of a program would let a workflow read that it does not read now. Such a program is asked about
//! each of them first (`ApprovalKind::FileUse`): what the workflow reads is what its results can show.

use super::{LocalEngine, elsewhere, portable::INPUTS_DIR};
use crate::{DocId, ValueSet, sends::Reading};
use graft_graph::{EditOp, GraphDoc, Input, Origin, Transaction};
use graft_types::{
    FileRef, NodeId, Reach, folder,
    reach::{font_path, names_font, reads_path},
};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

/// Texts of a path that the run puts together, as the question shows them.
const TEXTS: usize = 6;

/// One file or folder that is new to the workflow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Brought {
    /// By its full path.
    Path(PathBuf),
    /// A path that only the run puts together, in words.
    Made(String),
}

/// What changes.
pub enum Change<'a> {
    Edit(Vec<EditOp>),
    /// An edit of this origin is taken back.
    Undo(&'a str, Origin),
    /// Runs with these values.
    Values(&'a [ValueSet]),
}

impl LocalEngine {
    /// The files and folders that `doc` would read after this change, and neither reads now nor has in its own folder. The
    /// disk is asked only about what lies in that folder. None for a change that would be refused.
    pub fn brought_in(&self, doc: &DocId, change: Change<'_>) -> Vec<Brought> {
        let Some((now, dir)) = self.with_session(doc, |s| {
            let dir = s.path().and_then(|p| p.parent()).map(PathBuf::from);
            (s.snapshot(), dir)
        }) else {
            return Vec::new();
        };
        let then: Vec<GraphDoc> = match change {
            Change::Edit(ops) => {
                let tx = Transaction {
                    ops,
                    label: None,
                    coalesce: None,
                };
                let then = self.with_session(doc, |s| s.preview(&tx, None).ok());
                then.flatten().map(|(_, graph)| graph).into_iter().collect()
            }
            Change::Undo(edit, origin) => {
                let then = self.with_session(doc, |s| s.take_back(edit, origin, None, true).ok());
                then.flatten().map(|(_, graph)| graph).into_iter().collect()
            }
            Change::Values(sets) => {
                let of = |set: &ValueSet| {
                    let mut graph = (*now).clone();
                    for given in self.places(&now, set).ok()? {
                        let node = graph.node_mut(&given.scope, &given.to.node)?;
                        let value = given.value;
                        node.inputs.insert(given.to.port, Input::Const { value });
                    }
                    Some(graph)
                };
                sets.iter().filter_map(of).collect()
            }
        };
        let before = self.read_by(&now, dir.as_deref());
        let own = Reach::new(dir.as_deref(), []);
        let mut out = BTreeMap::new();
        for graph in &then {
            out.extend(self.read_by(graph, dir.as_deref()));
        }
        out.retain(|key, _| !before.contains_key(key));
        let mut new = Vec::new();
        for brought in out.into_values() {
            match brought {
                Brought::Path(path) if own.holds(&path) && own.allows_folder(&path) => {
                    new.extend(own.named_outside(&path).into_iter().map(Brought::Path));
                }
                Brought::Path(path) => {
                    // What it names beside itself goes with it, and nothing else.
                    let beside = Reach::new(path.parent(), []);
                    new.extend(beside.named_outside(&path).into_iter().map(Brought::Path));
                    new.push(Brought::Path(path));
                }
                made => new.push(made),
            }
        }
        new
    }

    /// The files and folders a workflow names, by what tells each from another.
    fn read_by(&self, graph: &GraphDoc, dir: Option<&Path>) -> BTreeMap<String, Brought> {
        let shared = self.config.data_dir.join(INPUTS_DIR);
        let dir = dir.unwrap_or(&shared);
        let mut out = BTreeMap::new();
        let mut path = |path: PathBuf| {
            out.insert(path.to_string_lossy().into_owned(), Brought::Path(path));
        };
        let defaults = graph.subgraphs.values().flat_map(|s| &s.inputs);
        let mut values: Vec<&serde_json::Value> =
            defaults.filter_map(|i| i.default.as_ref()).collect();
        let reading = Reading(graph);
        values.extend(
            reading
                .all()
                .flat_map(|(_, n)| n.inputs.values())
                .filter_map(|input| match input {
                    Input::Const { value } => Some(value),
                    Input::Link { .. } => None,
                }),
        );
        for value in values {
            let mut files = Vec::new();
            elsewhere::files(value, &mut files);
            let files = files.iter().filter(|f| !f.path.trim().is_empty());
            files.for_each(|f| path(f.resolve_in(dir)));
        }
        let assets = graph.assets.values().flat_map(|a| &a.files);
        for file in assets.filter_map(|f| f.path.clone()) {
            path(
                FileRef {
                    path: file,
                    sha256: None,
                }
                .resolve_in(dir),
            );
        }
        let mut made = BTreeMap::new();
        for (at, node) in reading.all() {
            let Some(spec) = self.specs().spec(&node.ty) else {
                continue;
            };
            for port in node.inputs.keys() {
                let whole = reads_path(&spec, port);
                if !whole && !names_font(&spec, port) {
                    continue;
                }
                let mut given = Vec::new();
                reading.given(at, port, 0, &mut given);
                for one in given {
                    match one {
                        Ok(text) if whole || font_path(text) => {
                            if let Some(typed) = folder::typed(text) {
                                path(dir.join(typed));
                            }
                        }
                        Ok(_) => {}
                        Err(source) => {
                            let (texts, key) = reading.made_from(source);
                            let what = made_of(&texts, source.1);
                            made.insert(key, Brought::Made(what));
                        }
                    }
                }
            }
        }
        out.extend(made);
        out
    }
}

/// "a path the run puts together from “/home”, “pictures”".
fn made_of(texts: &[&str], node: &NodeId) -> String {
    let cut = |t: &&str| {
        let short: String = t.trim().chars().take(120).collect();
        format!("“{short}”")
    };
    let all: Vec<String> = texts.iter().take(TEXTS).map(cut).collect();
    let more = match texts.len() > TEXTS {
        true => " and more",
        false => "",
    };
    match all.is_empty() {
        true => format!("a path that only the run knows, from the node {node}"),
        false => format!(
            "a path that the run puts together from {}{more}",
            all.join(", ")
        ),
    }
}

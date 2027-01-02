//! Workflows that came from elsewhere ([`crate::PublishTrust`]): each way one is opened ends here, and what one may read.

use super::{LocalEngine, docs::read_graph};
use crate::DocId;
use graft_graph::{Chosen, FileSite, GraphDoc, Input, Node, Scope};
use graft_types::{
    FileRef, InPortRef, NodeId, NodeTypeRef, PortName, Reach, folder,
    reach::{font_path, names_font, reads_path},
};
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    sync::{Arc, mpsc},
    time::Duration,
};

/// How long a start waits for the recent workflows to be read: one can lie on a server that does not answer.
const RECENT: Duration = Duration::from_secs(3);
/// A text is followed through this many nodes to the input it goes to.
const DEEP: usize = 8;

pub(super) fn files(v: &Value, out: &mut Vec<FileRef>) {
    match v {
        Value::Array(items) => items.iter().for_each(|v| files(v, out)),
        Value::Object(_) => out.extend(serde_json::from_value::<FileRef>(v.clone())),
        _ => {}
    }
}

/// The files a value given for one run names, and the folder when it is the full path of one.
pub(super) fn named(value: &Value, dir: &Path) -> Vec<PathBuf> {
    let mut all = Vec::new();
    files(value, &mut all);
    let text = value.as_str().and_then(folder::typed);
    let text = text.filter(|p| p.is_absolute());
    all.iter().map(|f| f.resolve_in(dir)).chain(text).collect()
}

/// The place of an input as a leave is remembered by.
pub(super) fn place(scope: &Scope, to: &InPortRef) -> String {
    format!("{scope} {to}")
}

impl LocalEngine {
    /// A workflow was opened from this file (a picture, a bundle or a workflow), by the window or by the engine.
    pub fn arrived_from(&self, graph: &GraphDoc, file: &Path) {
        let trust = self.publish_trust();
        let ours = crate::templates::is_shipped(file)
            // A picture Graft wrote down when it made it is as much the user's own as the workflow that made it.
            || (super::docs::is_png(file) && self.runtime.records().plain_of(file).is_some());
        if ours {
            trust.saved(graph);
        }
        trust.arrived(graph);
    }

    /// The open document `doc` is the workflow file `file`, as it is there.
    pub fn is_file_of(&self, doc: &DocId, file: PathBuf) {
        let Some(graph) = self.with_session(doc, |s| {
            s.mark_saved(file.clone());
            s.snapshot()
        }) else {
            return;
        };
        self.arrived_from(&graph, &file);
        self.reach_of(doc);
    }

    /// `copy` is the open document `doc` under a new identity ([`crate::PublishTrust::copied`]).
    pub fn copy_made(&self, doc: &DocId, copy: &GraphDoc) {
        self.reach_of(doc);
        if let Some(from) = self.with_session(doc, |s| s.snapshot()) {
            self.publish_trust().copied(&from.id, copy, None);
        }
    }

    /// A workflow leaves the folder its files lie in, or they go along to this one: it goes on reading them there.
    pub fn files_stay(&self, id: &str, folder: &Path) {
        let folder = [folder.to_owned()].into();
        (self.publish_trust()).grant(id, "the folder its files are in", &folder, None);
    }

    /// What a workflow may read when its relative files lie in `folder`; `None`: everything.
    pub(crate) fn reach(&self, id: &str, folder: Option<&Path>) -> Option<Arc<Reach>> {
        // The folder that documents without a file share belongs to none of them.
        let folder =
            folder.filter(|f| *f != self.config.data_dir.join(super::portable::INPUTS_DIR));
        self.publish_trust().reach(id, folder).map(Arc::new)
    }

    /// What an open document may read. What its user or an agent set in it since the last call is part of that from now on.
    pub(crate) fn reach_of(&self, doc: &DocId) -> Option<Arc<Reach>> {
        let (graph, folder, chosen) = self.with_session(doc, |s| {
            let folder = s.path().and_then(|p| p.parent()).map(PathBuf::from);
            (s.snapshot(), folder, s.take_chosen())
        })?;
        let mut places: BTreeMap<(Scope, InPortRef), BTreeSet<PathBuf>> = BTreeMap::new();
        for Chosen { scope, to, value } in chosen {
            let paths = self.paths_in(&graph, &scope, &to, &value, folder.as_deref());
            if !paths.is_empty() {
                places.entry((scope, to)).or_default().extend(paths);
            }
        }
        for ((scope, to), paths) in places {
            let now = value_at(&graph, &scope, &to);
            let now = now.map(|v| self.paths_in(&graph, &scope, &to, v, folder.as_deref()));
            let now = now.unwrap_or_default();
            self.publish_trust()
                .grant(&graph.id, &place(&scope, &to), &paths, Some(&now));
        }
        let reach = self.reach(&graph.id, folder.as_deref());
        self.with_session(doc, |s| s.set_reach(reach.clone()));
        reach
    }

    /// The files and folders a value of this input names.
    fn paths_in(
        &self,
        graph: &GraphDoc,
        scope: &Scope,
        to: &InPortRef,
        value: &Value,
        dir: Option<&Path>,
    ) -> BTreeSet<PathBuf> {
        let shared = self.config.data_dir.join(super::portable::INPUTS_DIR);
        let dir = dir.unwrap_or(&shared);
        let mut named = Vec::new();
        files(value, &mut named);
        let mut out: BTreeSet<PathBuf> = named.iter().map(|f| f.resolve_in(dir)).collect();
        if let Some(text) = value.as_str()
            && let Some(path) = folder::typed(text)
            && self.takes_path(graph, scope, to, text, 0)
        {
            out.insert(dir.join(path));
        }
        out
    }

    /// Whether a text at this input is the path of something that is read, here or where the node hands it on.
    fn takes_path(
        &self,
        graph: &GraphDoc,
        scope: &Scope,
        to: &InPortRef,
        text: &str,
        deep: usize,
    ) -> bool {
        if deep > DEEP {
            return false;
        }
        let on = |scope: &Scope, from: &NodeId, port: Option<&PortName>| {
            let nodes = graph.scope_nodes(scope).into_iter().flat_map(|n| n.iter());
            let inputs = nodes.flat_map(|(id, n)| n.inputs.iter().map(move |(p, i)| (id, p, i)));
            let mut to = inputs.filter_map(|(id, p, input)| match input {
                Input::Link { from: f } if f.node == *from && port.is_none_or(|p| f.port == *p) => {
                    Some(InPortRef {
                        node: id.clone(),
                        port: p.clone(),
                    })
                }
                _ => None,
            });
            to.any(|to| self.takes_path(graph, scope, &to, text, deep + 1))
        };
        if to.node.as_str() == NodeId::SUBGRAPH_INPUTS {
            return on(scope, &to.node, Some(&to.port));
        }
        let Some(node) = graph.node(scope, &to.node) else {
            return false;
        };
        if let NodeTypeRef::Subgraph(sub) = &node.ty {
            let inner = NodeId::new(NodeId::SUBGRAPH_INPUTS);
            return on(&Scope::Subgraph(sub.clone()), &inner, Some(&to.port));
        }
        self.reads_at(node, &to.port, text) || on(scope, &to.node, None)
    }

    fn reads_at(&self, node: &Node, port: &PortName, text: &str) -> bool {
        self.specs().spec(&node.ty).is_some_and(|spec| {
            reads_path(&spec, port) || (names_font(&spec, port) && font_path(text))
        })
    }

    /// The inputs that name a folder to read or a font file, as texts.
    pub(super) fn path_sites(&self, graph: &GraphDoc) -> Vec<FileSite> {
        let mut out = Vec::new();
        for scope in graph.scopes() {
            for (id, node) in graph.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
                for (port, input) in &node.inputs {
                    if let Input::Const { value } = input
                        && let Some(text) = value.as_str()
                        && self.reads_at(node, port, text)
                    {
                        out.push(FileSite {
                            scope: scope.clone(),
                            to: InPortRef {
                                node: id.clone(),
                                port: port.clone(),
                            },
                            index: None,
                            file: FileRef {
                                path: text.to_owned(),
                                sha256: None,
                            },
                        });
                    }
                }
            }
        }
        out
    }

    /// The files and folders that go to the sites of a workflow, or what it makes of them
    /// ([`crate::publish_trust::files_sent`]).
    pub fn files_sent(&self, graph: &GraphDoc) -> Vec<String> {
        crate::publish_trust::files_sent(graph, &|node, port| {
            (self.specs().spec(&node.ty)).is_some_and(|spec| reads_path(&spec, port))
        })
    }

    /// The recent workflows and those open in the last session.
    pub(super) fn listed_workflows(&self) -> Vec<PathBuf> {
        listed_in(&self.config.ui_folder())
    }

    /// The first start of 0.1.7: the recent workflows, the tabs of the last session and the user's templates are made
    /// here, also those that an agent or 0.1.0 saved without a word about it.
    pub(super) fn take_recent(&self) {
        let trust = self.publish_trust();
        if !trust.wants_recent() {
            return;
        }
        let ui = self.config.ui_folder();
        let templates = crate::templates::own::folder(&self.config.data_dir);
        let (done, wait) = mpsc::channel();
        std::thread::spawn(move || {
            let listed = listed_in(&ui).into_iter();
            let own = std::fs::read_dir(templates).into_iter().flatten().flatten();
            let files: BTreeSet<PathBuf> = (listed.chain(own.map(|e| e.path())))
                .filter(|p| graft_types::docfile::is_workflow_file(p))
                .collect();
            let docs: Vec<GraphDoc> = files.iter().filter_map(|p| read_graph(p).ok()).collect();
            trust.take_recent(&docs);
            let _ = done.send(());
        });
        if wait.recv_timeout(RECENT).is_err() {
            tracing::warn!("the recent workflows take long to read: that goes on beside the start");
        }
    }
}

/// The files the app's lists name: the recent workflows and the tabs of the last session.
fn listed_in(ui: &std::path::Path) -> Vec<PathBuf> {
    let json = |name: &str| -> Value {
        let text = std::fs::read(ui.join(name)).unwrap_or_default();
        serde_json::from_slice(&text).unwrap_or_default()
    };
    let (recent, tabs) = (json("recent.json"), json("tabs.json"));
    let listed = recent.as_array().into_iter().flatten();
    let listed = listed.chain(tabs["tabs"].as_array().into_iter().flatten());
    let listed = listed.filter_map(|e| e["path"].as_str()).map(PathBuf::from);
    listed.collect()
}

/// The constant at an input; for `$in:<name>` the value the subgraph's input has by itself.
fn value_at<'g>(graph: &'g GraphDoc, scope: &Scope, to: &InPortRef) -> Option<&'g Value> {
    if let (Scope::Subgraph(sub), NodeId::SUBGRAPH_INPUTS) = (scope, to.node.as_str()) {
        let inputs = &graph.subgraphs.get(sub)?.inputs;
        return inputs.iter().find(|i| i.name == to.port)?.default.as_ref();
    }
    match graph.node(scope, &to.node)?.inputs.get(&to.port)? {
        Input::Const { value } => Some(value),
        Input::Link { .. } => None,
    }
}

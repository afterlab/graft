//! The workflow as the runs see it: which one a run is of (also in a later session), what counts for how long it takes,
//! and its seeds.

use gpui_kit::*;
use graft_core::RunPlace;
use graft_graph::{EditOp, GraphDoc, Input, NodeMap, Scope, Transaction};
use graft_types::{InPortRef, PortName, WidgetHint};
use serde_json::{Value, json};
use std::hash::{DefaultHasher, Hash, Hasher};

use super::view::CanvasView;
use super::workflows::title_of;

const SEED: &str = "Seed";
const TEXT: &str = "String";

impl CanvasView {
    /// The workflow of an open tab, as the engine keeps it with its runs.
    pub fn place_of(&self, uid: u64) -> Option<RunPlace> {
        let editor = self.editor_of(uid)?;
        Some(RunPlace { title: title_of(editor), path: editor.path(), graph: editor.doc().id.clone() })
    }

    /// The open tab with this workflow.
    pub fn tab_at(&self, place: &RunPlace) -> Option<u64> {
        self.open_uids().find(|uid| self.place_of(*uid).is_some_and(|p| p.same(place)))
    }

    pub fn open_tabs(&self) -> impl Iterator<Item = u64> + '_ {
        self.open_uids()
    }

    /// The engine's document of an open tab.
    pub fn engine_doc(&self, uid: u64) -> Option<graft_core::DocId> {
        self.editor_of(uid)?.doc_id().cloned()
    }

    /// Whether an input is a seed or a text somebody writes (a choice is a text too, and counts).
    fn varies_freely(&self, node: &graft_graph::Node, port: &PortName) -> bool {
        let Some(spec) = self.editor.catalog().resolve(&node.ty) else { return false };
        spec.inputs.iter().find(|p| p.name == *port).is_some_and(|p| match p.ty.to_string().as_str() {
            SEED => true,
            TEXT => p.constraints.choices.is_empty() && !matches!(p.widget, Some(WidgetHint::Select {})),
            _ => false,
        })
    }

    /// A number for the workflow as far as it counts for the time a run takes: everything but its seeds, its texts, the
    /// names and the layout.
    pub fn work_id(&self, uid: u64) -> Option<u64> {
        let doc = self.doc_of(uid)?;
        let mut hash = DefaultHasher::new();
        let mut scope = |name: &str, nodes: &NodeMap| {
            name.hash(&mut hash);
            for (id, node) in nodes.iter() {
                (id.to_string(), node.ty.to_string(), format!("{:?}", node.mode)).hash(&mut hash);
                for (key, value) in &node.props {
                    (key, value.to_string()).hash(&mut hash);
                }
                for (port, input) in &node.inputs {
                    match input {
                        Input::Link { from } => (port.to_string(), from.to_string()).hash(&mut hash),
                        Input::Const { value } => {
                            if !self.varies_freely(node, port) {
                                (port.to_string(), value.to_string()).hash(&mut hash);
                            }
                        }
                    }
                }
            }
        };
        scope("", &doc.nodes);
        for (id, sub) in &doc.subgraphs {
            scope(&id.to_string(), &sub.nodes);
        }
        Some(hash.finish())
    }

    /// The seeds of the workflow on screen that stay the same from run to run, with what they are now.
    fn still_seeds(&self, doc: &GraphDoc) -> Vec<(Scope, InPortRef, Value)> {
        let mut found = Vec::new();
        let subgraphs = doc.subgraphs.iter().map(|(id, sub)| (Scope::Subgraph(id.clone()), &sub.nodes));
        for (scope, nodes) in std::iter::once((Scope::Root, &doc.nodes)).chain(subgraphs) {
            for (id, node) in nodes.iter() {
                let Some(spec) = self.editor.catalog().resolve(&node.ty) else { continue };
                for port in spec.inputs.iter().filter(|p| p.ty.to_string() == SEED) {
                    let value = match node.inputs.get(&port.name) {
                        Some(Input::Link { .. }) => continue,
                        Some(Input::Const { value }) => value.clone(),
                        None => port.default.clone().unwrap_or_default(),
                    };
                    if matches!(value["mode"].as_str(), Some("random" | "increment")) {
                        continue;
                    }
                    found.push((scope.clone(), InPortRef { node: id.clone(), port: port.name.clone() }, value));
                }
            }
        }
        found
    }

    /// Whether there is a seed to vary.
    pub fn can_vary(&self) -> bool {
        !self.still_seeds(&self.editor.doc()).is_empty()
    }

    /// Every seed that stays the same gets a new value for each run: one edit, which Undo takes back.
    pub fn vary_seeds(&mut self, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let ops = self.still_seeds(&doc).into_iter().map(|(scope, to, value)| {
            // A plain number is a fixed seed; other fields of the value stay.
            let mut new = match value {
                Value::Object(_) => value,
                number => json!({"value": number.as_u64().unwrap_or(0)}),
            };
            new["mode"] = json!("random");
            EditOp::SetInput { scope, to, value: new }
        });
        let ops: Vec<EditOp> = ops.collect();
        if ops.is_empty() {
            return;
        }
        self.end_coalescing();
        self.transact(Transaction { ops, label: Some("Vary the seed".into()), coalesce: None }, cx);
    }
}

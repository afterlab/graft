//! The resolved document written into manifests: the working copy (overrides applied) with every seed
//! fixed and every `auto` constant resolved, for the nodes that exist in the user document. A seed that a call gives to its
//! subgraph is fixed at the call, so the wires inside stay.

use crate::Edit;
use crate::diags::Diags;
use graft_graph::{GraphDoc, Input, Scope, Severity};
use graft_types::{NodeId, NodeTypeRef, PortName, Type};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

fn name(scope: &Scope, node: &NodeId, port: &PortName) -> String {
    format!("{scope}/{node}:{port}")
}

pub(crate) fn apply(mut doc: GraphDoc, edits: &[Edit], diags: &mut Diags) -> GraphDoc {
    let own = |e: &Edit| name(&e.scope, &e.node, &e.port);
    let place = |e: &Edit| (e.place.as_ref()).map(|(scope, to)| name(scope, &to.node, &to.port));
    let mut given: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for e in edits {
        if let Some(place) = place(e) {
            given.entry(place).or_default().insert(e.value.to_string());
        }
    }
    // One random seed of a call is drawn for each node that reads it: then each keeps its own.
    let at_call = |e: &Edit| place(e).is_some_and(|p| given[&p].len() == 1);
    let inside: BTreeSet<String> = edits.iter().filter(|e| !at_call(e)).map(own).collect();
    let mut by_port: BTreeMap<String, Vec<&Edit>> = BTreeMap::new();
    for e in edits {
        match &e.place {
            Some((scope, to)) if !inside.contains(&own(e)) => {
                let value = of_call(&doc, scope, &to.node, &to.port, &e.value);
                if let Some(call) = doc.node_mut(scope, &to.node) {
                    call.inputs.insert(to.port.clone(), Input::Const { value });
                }
            }
            _ => by_port.entry(own(e)).or_default().push(e),
        }
    }
    for (place, list) in by_port {
        let first = list[0];
        if list.iter().any(|e| e.value != first.value) {
            // A subgraph called several times resolved one seed per call: those live in `plan.seeds`.
            let msg = format!(
                "{place} resolves to a different value in each call; the values are recorded per call path"
            );
            diags.root(Severity::Info, "seed.per_call", msg, None);
            continue;
        }
        if let Some(node) = doc.node_mut(&first.scope, &first.node) {
            node.inputs.insert(
                first.port.clone(),
                Input::Const {
                    value: first.value.clone(),
                },
            );
        }
    }
    doc
}

/// A fixed seed as this input of a call takes it: an `Int` takes the number alone.
fn of_call(doc: &GraphDoc, scope: &Scope, call: &NodeId, port: &PortName, seed: &Value) -> Value {
    let sub = match doc.node(scope, call).map(|n| &n.ty) {
        Some(NodeTypeRef::Subgraph(id)) => doc.subgraphs.get(id),
        _ => None,
    };
    let input = sub.and_then(|s| s.inputs.iter().find(|i| i.name == *port));
    match input.and_then(|i| i.ty.concrete()) {
        Some(Type::Seed) | None => seed.clone(),
        Some(_) => seed["value"].clone(),
    }
}

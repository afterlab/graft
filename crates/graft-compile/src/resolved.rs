//! The resolved document written into manifests: the working copy (overrides applied) with every seed
//! fixed and every `auto` constant resolved, for the nodes that exist in the user document.

use crate::Edit;
use crate::diags::Diags;
use graft_graph::{GraphDoc, Input, Severity};
use std::collections::BTreeMap;

pub(crate) fn apply(mut doc: GraphDoc, edits: &[Edit], diags: &mut Diags) -> GraphDoc {
    let mut by_port: BTreeMap<String, Vec<&Edit>> = BTreeMap::new();
    for e in edits {
        by_port
            .entry(format!("{}/{}:{}", e.scope, e.node, e.port))
            .or_default()
            .push(e);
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

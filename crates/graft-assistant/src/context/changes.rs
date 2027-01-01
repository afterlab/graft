//! What changed in a workflow since somebody read it, in short lines.

use super::{fit, problems::place};
use graft_core::graph::{Changes, GraphDoc, Input};
use graft_mcp::lines::{Place, Types, Which, lines, short_value};
use serde_json::Value;
use std::{collections::BTreeSet, fmt::Write};

/// Bytes of a value as it was.
const WAS: usize = 80;

fn value(input: Option<&Input>) -> String {
    match input {
        None => "not set".into(),
        Some(Input::Link { from }) => from.to_string(),
        Some(Input::Const { value }) => short_value(value),
    }
}

/// Every change between two states; `doc` is the later one. Empty: none.
pub fn told(changes: &Changes, doc: &GraphDoc, types: &Types) -> String {
    let mut out = String::new();
    let added: BTreeSet<Place> = (changes.nodes_added.iter())
        .map(|n| (n.scope.clone(), n.node.clone()))
        .collect();
    if !added.is_empty() {
        let _ = write!(out, "added:\n{}", lines(doc, types, &Which::Only(&added)));
    }
    let gone = changes.nodes_removed.iter().map(|n| {
        let at = place(&n.scope, Some(&n.node), None);
        format!("{at} ({})", types.name(&n.r#type))
    });
    let gone: Vec<String> = gone.collect();
    if !gone.is_empty() {
        let _ = writeln!(out, "removed: {}", gone.join(", "));
    }
    for c in &changes.nodes_changed {
        let at = place(&c.scope, Some(&c.node), None);
        let show = |v: &Value| match v {
            Value::Null => "none".to_owned(),
            v => fit(&short_value(v), WAS),
        };
        let _ = writeln!(
            out,
            "changed: {at} {}: {} (was {})",
            c.field,
            show(&c.after),
            show(&c.before)
        );
    }
    for c in &changes.inputs_changed {
        // The lines of new nodes have theirs, and nobody asks for those of a node that is gone.
        let new = added.contains(&(c.scope.clone(), c.to.node.clone()));
        if new || (!c.to.node.is_subgraph_outputs() && doc.node(&c.scope, &c.to.node).is_none()) {
            continue;
        }
        let at = place(&c.scope, Some(&c.to.node), Some(&c.to.port));
        let _ = writeln!(
            out,
            "changed: {at}={} (was {})",
            value(c.after.as_ref()),
            fit(&value(c.before.as_ref()), WAS)
        );
    }
    if !changes.other.is_empty() {
        let _ = writeln!(out, "also changed: {}", changes.other.join(", "));
    }
    out
}

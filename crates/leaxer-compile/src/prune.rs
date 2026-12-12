//! Targets and step 8: keep only what a target needs. Pruning runs once before the type check (so a
//! half-built branch never blocks a run) and again after folding (lazy inputs dropped by a constant
//! selector take their exclusive upstream with them).

use crate::diags::Diags;
use crate::flat::{FIn, Flat, Idx};
use crate::{NodePath, Targets};
use leaxer_graph::Severity;
use leaxer_types::*;
use std::collections::BTreeSet;

/// What a plan must produce.
#[derive(Clone, Debug)]
pub(crate) enum Tgt {
    /// Every output of a node (output nodes, explicit targets).
    Node(Idx),
    /// One named value (interface or body outputs).
    Out { name: Option<PortName>, src: FIn },
}

pub(crate) fn root_targets(flat: &Flat, targets: &Targets, diags: &mut Diags) -> Vec<Tgt> {
    match targets {
        Targets::AllOutputs => output_nodes(flat),
        Targets::Interface => {
            if flat.outputs.is_empty() {
                diags.root(Severity::Error, "interface.bind", "the graph declares no interface outputs", None);
            }
            flat.outputs.iter().map(|(n, src)| Tgt::Out { name: Some(n.clone()), src: src.clone() }).collect()
        }
        Targets::Nodes(paths) => paths.iter().flat_map(|p| by_path(flat, p, diags)).collect(),
    }
}

/// A body's outputs plus the output nodes inside it.
pub(crate) fn body_targets(flat: &Flat) -> Vec<Tgt> {
    let mut out: Vec<Tgt> = flat.outputs.iter().map(|(n, src)| Tgt::Out { name: Some(n.clone()), src: src.clone() }).collect();
    out.extend(output_nodes(flat));
    out
}

fn output_nodes(flat: &Flat) -> Vec<Tgt> {
    flat.nodes.iter().enumerate().filter(|(_, n)| n.alive && n.spec.output_node).map(|(i, _)| Tgt::Node(i)).collect()
}

fn by_path(flat: &Flat, path: &NodePath, diags: &mut Diags) -> Vec<Tgt> {
    if let Some(i) = flat.nodes.iter().position(|n| n.path == *path) {
        return vec![Tgt::Node(i)];
    }
    if let Some(outs) = flat.calls.get(&path.0) {
        return outs.iter().map(|(n, src)| Tgt::Out { name: Some(n.clone()), src: src.clone() }).collect();
    }
    diags.root(Severity::Error, "node.unknown", format!("target {path} is not a node of this graph"), None);
    Vec::new()
}

/// The node a target needs (after aliases), if any.
pub(crate) fn target_node(flat: &Flat, t: &Tgt) -> Option<Idx> {
    match t {
        Tgt::Node(i) => Some(*i),
        Tgt::Out { src, .. } => match flat.chase(src) {
            FIn::Link(i, _) => Some(i),
            _ => None,
        },
    }
}

/// Marks every node no target reaches as removed.
pub(crate) fn keep_reachable(flat: &mut Flat, tgts: &[Tgt]) {
    let mut keep = BTreeSet::new();
    let mut stack: Vec<Idx> = tgts.iter().filter_map(|t| target_node(flat, t)).filter(|&i| flat.nodes[i].alive).collect();
    while let Some(i) = stack.pop() {
        if keep.insert(i) {
            stack.extend(flat.sources(i));
        }
    }
    for (i, n) in flat.nodes.iter_mut().enumerate() {
        n.alive &= keep.contains(&i);
    }
}

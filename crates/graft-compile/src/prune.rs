//! Targets and step 8: keep only what a target needs. Targets are the output and side-effect nodes
//! (or what the run names). Pruning runs once before the type check, so a node that feeds no target
//! is not run, not checked and reports nothing (a half-built or unused branch never blocks a run), and
//! again after folding (lazy inputs dropped by a constant selector take their exclusive upstream with
//! them).

use crate::diags::{Diags, Found};
use crate::flat::{FIn, Failed, Flat, Idx};
use crate::{NodePath, Targets};
use graft_graph::Severity;
use graft_types::*;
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
                diags.root(
                    Severity::Error,
                    "interface.bind",
                    "the graph declares no interface outputs",
                    None,
                );
            }
            flat.outputs
                .iter()
                .map(|(n, src)| Tgt::Out {
                    name: Some(n.clone()),
                    src: src.clone(),
                })
                .collect()
        }
        Targets::Nodes(paths) => paths.iter().flat_map(|p| by_path(flat, p, diags)).collect(),
    }
}

/// A body's outputs plus the output nodes inside it.
pub(crate) fn body_targets(flat: &Flat) -> Vec<Tgt> {
    let mut out: Vec<Tgt> = flat
        .outputs
        .iter()
        .map(|(n, src)| Tgt::Out {
            name: Some(n.clone()),
            src: src.clone(),
        })
        .collect();
    out.extend(output_nodes(flat));
    out
}

/// Output nodes and side-effect nodes: they run even when nothing reads them.
fn output_nodes(flat: &Flat) -> Vec<Tgt> {
    flat.nodes
        .iter()
        .enumerate()
        .filter(|(_, n)| n.alive && (n.spec.output_node || n.spec.effect.is_some()))
        .map(|(i, _)| Tgt::Node(i))
        .collect()
}

fn by_path(flat: &Flat, path: &NodePath, diags: &mut Diags) -> Vec<Tgt> {
    if let Some(i) = flat.nodes.iter().position(|n| n.path == *path) {
        return vec![Tgt::Node(i)];
    }
    if let Some(outs) = flat.calls.get(&path.0) {
        return outs
            .iter()
            .map(|(n, src)| Tgt::Out {
                name: Some(n.clone()),
                src: src.clone(),
            })
            .collect();
    }
    diags.root(
        Severity::Error,
        "node.unknown",
        format!("target {path} is not a node of this graph"),
        None,
    );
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

/// Reports the inlining diagnostics (`Flat::deferred`) of what the targets need, after the first
/// `keep_reachable`: those of alive nodes (and of calls with alive nodes inside), and those of nodes
/// that could not be inlined when they are needed by themselves or a needed node reads them.
pub(crate) fn report_needed(flat: &mut Flat, diags: &mut Diags) {
    let alive: Vec<&str> = flat
        .nodes
        .iter()
        .filter(|n| n.alive)
        .map(|n| n.path.0.as_str())
        .collect();
    let under = |p: &str| {
        alive
            .iter()
            .any(|a| *a == p || (a.starts_with(p) && a.as_bytes().get(p.len()) == Some(&b'/')))
    };
    let mut needed: BTreeSet<NodePath> = flat
        .deferred
        .iter()
        .filter(|d| d.failed == Some(true))
        .map(|d| d.path.clone())
        .collect();
    loop {
        let more: Vec<NodePath> = flat
            .dangling
            .iter()
            .filter(|d| !needed.contains(&d.of) && (needed.contains(&d.by) || under(&d.by.0)))
            .map(|d| d.of.clone())
            .collect();
        if more.is_empty() {
            break;
        }
        needed.extend(more);
    }
    let by_itself = flat.deferred.iter().filter(|d| d.failed.is_some());
    let by_itself = by_itself.filter(|d| needed.contains(&d.path));
    flat.failed = by_itself
        .map(|d| (d.path.clone(), (d.diag.scope.clone(), d.diag.node.clone())))
        .map(|(path, (scope, node))| Failed {
            own: flat
                .deferred
                .iter()
                .any(|d| d.path == path && d.failed == Some(true)),
            path,
            place: node.map(|n| (scope, n)),
        })
        .collect();
    for d in std::mem::take(&mut flat.deferred) {
        let keep = match d.failed {
            Some(_) => needed.contains(&d.path),
            None => under(&d.path.0),
        };
        if keep {
            diags.0.push(Found {
                port: d.diag.port.clone(),
                diag: d.diag,
                path: Some(d.path),
                unused: false,
            });
        }
    }
}

/// Marks every node no target reaches as removed.
pub(crate) fn keep_reachable(flat: &mut Flat, tgts: &[Tgt]) {
    let mut keep = BTreeSet::new();
    let mut stack: Vec<Idx> = tgts
        .iter()
        .filter_map(|t| target_node(flat, t))
        .filter(|&i| flat.nodes[i].alive)
        .collect();
    while let Some(i) = stack.pop() {
        if keep.insert(i) {
            stack.extend(flat.sources(i));
        }
    }
    for (i, n) in flat.nodes.iter_mut().enumerate() {
        n.alive &= keep.contains(&i);
    }
}

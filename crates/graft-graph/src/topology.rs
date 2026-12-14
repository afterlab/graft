//! Graph shape queries: reachability, cycles inside a scope and through subgraph calls.

use crate::{GraphDoc, Scope};
use graft_types::*;
use std::collections::{BTreeMap, BTreeSet};

/// Producer → consumers within one scope (subgraph `$in` is not a node and has no consumers entry),
/// named wires (Set → Get) included.
pub(crate) fn adjacency(doc: &GraphDoc, scope: &Scope) -> BTreeMap<NodeId, Vec<NodeId>> {
    let mut adj: BTreeMap<NodeId, Vec<NodeId>> = BTreeMap::new();
    for (to, from) in doc.links(scope) {
        adj.entry(from.node.clone()).or_default().push(to.node);
    }
    // A Get reads its Set's value: a link for cycles and reachability.
    if let Some(nodes) = doc.scope_nodes(scope) {
        for (set, get) in crate::named::ScopeWires::of(nodes).edges() {
            adj.entry(set).or_default().push(get);
        }
    }
    adj
}

/// A path `from` → … → `to` following links forward, endpoints included.
pub(crate) fn path(
    adj: &BTreeMap<NodeId, Vec<NodeId>>,
    from: &NodeId,
    to: &NodeId,
) -> Option<Vec<NodeId>> {
    let mut prev: BTreeMap<&NodeId, &NodeId> = BTreeMap::new();
    let mut seen: BTreeSet<&NodeId> = BTreeSet::from([from]);
    let mut stack = vec![from];
    while let Some(n) = stack.pop() {
        if n == to {
            let mut out = vec![n.clone()];
            let mut cur = n;
            while let Some(p) = prev.get(cur) {
                out.push((*p).clone());
                cur = p;
            }
            out.reverse();
            return Some(out);
        }
        for next in adj.get(n).into_iter().flatten() {
            if seen.insert(next) {
                prev.insert(next, n);
                stack.push(next);
            }
        }
    }
    None
}

/// Nodes of a scope that sit on a cycle (repeatedly dropping pure sources and pure sinks).
pub(crate) fn cyclic_nodes(doc: &GraphDoc, scope: &Scope) -> Vec<NodeId> {
    let adj = adjacency(doc, scope);
    let mut alive: BTreeSet<NodeId> = doc
        .scope_nodes(scope)
        .into_iter()
        .flat_map(|n| n.keys().cloned())
        .collect();
    loop {
        let before = alive.len();
        let has_in: BTreeSet<&NodeId> = adj
            .iter()
            .filter(|(p, _)| alive.contains(*p))
            .flat_map(|(_, cs)| cs)
            .filter(|c| alive.contains(*c))
            .collect();
        let has_out: BTreeSet<&NodeId> = adj
            .iter()
            .filter(|(p, cs)| alive.contains(*p) && cs.iter().any(|c| alive.contains(c)))
            .map(|(p, _)| p)
            .collect();
        let next: BTreeSet<NodeId> = alive
            .iter()
            .filter(|n| has_in.contains(n) && has_out.contains(n))
            .cloned()
            .collect();
        alive = next;
        if alive.len() == before {
            return alive.into_iter().collect();
        }
    }
}

/// A subgraph that (transitively) calls itself.
pub(crate) fn call_cycle(doc: &GraphDoc) -> Option<Vec<SubgraphId>> {
    let calls: BTreeMap<&SubgraphId, Vec<&SubgraphId>> = doc
        .subgraphs
        .iter()
        .map(|(id, sg)| {
            (
                id,
                sg.nodes
                    .values()
                    .filter_map(|n| {
                        if let NodeTypeRef::Subgraph(c) = &n.ty {
                            Some(c)
                        } else {
                            None
                        }
                    })
                    .collect(),
            )
        })
        .collect();
    for start in doc.subgraphs.keys() {
        let mut stack: Vec<(&SubgraphId, Vec<&SubgraphId>)> = vec![(start, vec![start])];
        let mut seen = BTreeSet::new();
        while let Some((cur, trail)) = stack.pop() {
            for next in calls.get(cur).into_iter().flatten() {
                if *next == start {
                    return Some(trail.iter().map(|s| (*s).clone()).collect());
                }
                if seen.insert(*next) {
                    let mut t = trail.clone();
                    t.push(next);
                    stack.push((next, t));
                }
            }
        }
    }
    None
}

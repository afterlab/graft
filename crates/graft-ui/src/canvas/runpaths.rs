//! The engine's node paths against this document: which paths a scope's nodes have (a group's
//! inner nodes are `group/inner`, nested groups chain, and one subgraph called twice has two sets),
//! and which paths a run of the document will execute (the "queued" set).

use graft_graph::{GraphDoc, Input, NodeMode, Scope};
use graft_types::{NodeTypeRef, SubgraphId};
use std::collections::HashSet;

use crate::editor::Catalog;

/// Groups nest at most this deep when walking (a document cannot call itself; this is a guard
/// against a malformed one).
const MAX_DEPTH: usize = 16;

fn join(prefix: &str, id: &str) -> String {
    if prefix.is_empty() { id.to_owned() } else { format!("{prefix}/{id}") }
}

/// The path prefixes under which the nodes of `scope` run: `""` for the root scope, otherwise one
/// per call chain from the root (`"g1"`, `"g1/g2"`, …). Empty when nothing calls the subgraph.
pub fn scope_prefixes(doc: &GraphDoc, scope: &Scope) -> Vec<String> {
    let Scope::Subgraph(target) = scope else { return vec![String::new()] };
    let mut found = Vec::new();
    collect(doc, &Scope::Root, "", target, 0, &mut found);
    found
}

fn collect(doc: &GraphDoc, scope: &Scope, prefix: &str, target: &SubgraphId, depth: usize, out: &mut Vec<String>) {
    let Some(nodes) = doc.scope_nodes(scope).filter(|_| depth < MAX_DEPTH) else { return };
    for (id, node) in nodes.iter() {
        if let NodeTypeRef::Subgraph(sg) = &node.ty {
            let path = join(prefix, id.as_str());
            if sg == target {
                out.push(path.clone());
            }
            collect(doc, &Scope::Subgraph(sg.clone()), &path, target, depth + 1, out);
        }
    }
}

/// Every path a run of the whole document executes: the output nodes and everything upstream of
/// them, and for a group among those the nodes inside it that feed the group's outputs or are
/// output nodes themselves (the group itself is not listed: it has no state of its own). Muted and
/// bypassed nodes do not run.
pub fn pending_paths(doc: &GraphDoc, catalog: &Catalog) -> Vec<String> {
    let mut out = Vec::new();
    walk(doc, catalog, &Scope::Root, "", 0, &mut out);
    out
}

/// Whether a Run of the whole document has anything to do: an output node (`pending_paths`) or an
/// active node with an effect, which the engine runs too.
pub fn runs_anything(doc: &GraphDoc, catalog: &Catalog) -> bool {
    // A node held by a bypassed or muted frame does not run either.
    let effect = |scope: Scope, nodes: &graft_graph::NodeMap| {
        let framed = doc.frame_modes(&scope);
        nodes.iter().any(|(id, n)| framed.get(id).copied().unwrap_or(n.mode) == NodeMode::Active && catalog.resolve(&n.ty).is_some_and(|s| s.effect.is_some()))
    };
    effect(Scope::Root, &doc.nodes) || doc.subgraphs.iter().any(|(id, sg)| effect(Scope::Subgraph(id.clone()), &sg.nodes)) || !pending_paths(doc, catalog).is_empty()
}

fn walk(doc: &GraphDoc, catalog: &Catalog, scope: &Scope, prefix: &str, depth: usize, out: &mut Vec<String>) {
    let Some(nodes) = doc.scope_nodes(scope).filter(|_| depth < MAX_DEPTH) else { return };
    let is_output = |node: &graft_graph::Node| catalog.resolve(&node.ty).is_some_and(|s| s.output_node);
    let framed = doc.frame_modes(scope);
    let mut stack: Vec<String> = nodes.iter().filter(|(id, n)| framed.get(*id).copied().unwrap_or(n.mode) == NodeMode::Active && is_output(n)).map(|(id, _)| id.to_string()).collect();
    if let Scope::Subgraph(sg) = scope
        && let Some(sub) = doc.subgraphs.get(sg)
    {
        stack.extend(sub.outputs.iter().filter_map(|o| Some(o.from.as_ref()?.node.to_string())));
    }
    upstream(doc, catalog, scope, prefix, depth, stack, out);
}

/// Every active node of `scope` the nodes in `stack` read (themselves included), as `walk` lists them;
/// true when the walk reached the scope's inputs (`$in`).
fn upstream(doc: &GraphDoc, catalog: &Catalog, scope: &Scope, prefix: &str, depth: usize, mut stack: Vec<String>, out: &mut Vec<String>) -> bool {
    let Some(nodes) = doc.scope_nodes(scope).filter(|_| depth < MAX_DEPTH) else { return false };
    let framed = doc.frame_modes(scope);
    let mut seen = HashSet::new();
    let mut inputs = false;
    while let Some(id) = stack.pop() {
        if id.starts_with('$') {
            inputs = true;
            continue;
        }
        if !seen.insert(id.clone()) {
            continue;
        }
        let nid = graft_types::NodeId::new(id.as_str());
        let Some(node) = nodes.get(&nid).filter(|n| framed.get(&nid).copied().unwrap_or(n.mode) == NodeMode::Active) else { continue };
        stack.extend(links(node));
        let path = join(prefix, &id);
        // A group never reports a state of its own (its nodes do): only what runs inside it is queued.
        match &node.ty {
            NodeTypeRef::Subgraph(sg) => walk(doc, catalog, &Scope::Subgraph(sg.clone()), &path, depth + 1, out),
            NodeTypeRef::Plugin { .. } => out.push(path),
        }
    }
    inputs
}

fn links(node: &graft_graph::Node) -> impl Iterator<Item = String> + '_ {
    node.inputs.values().filter_map(|i| if let Input::Link { from } = i { Some(from.node.to_string()) } else { None })
}

/// The paths a run that targets `targets` (Run to Here) executes: each target and what it reads,
/// out of a group through the group's inputs; the same rules as `pending_paths`.
pub fn paths_to(doc: &GraphDoc, catalog: &Catalog, targets: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for target in targets {
        walk_to(doc, catalog, &Scope::Root, "", target, 0, &mut out);
    }
    out.sort();
    out.dedup();
    out
}

/// Walks up from `rest`, a path under `scope`; true when the walk reached the scope's inputs.
fn walk_to(doc: &GraphDoc, catalog: &Catalog, scope: &Scope, prefix: &str, rest: &str, depth: usize, out: &mut Vec<String>) -> bool {
    let Some((head, tail)) = rest.split_once('/') else {
        return upstream(doc, catalog, scope, prefix, depth, vec![rest.to_owned()], out);
    };
    let Some(node) = doc.scope_nodes(scope).filter(|_| depth < MAX_DEPTH).and_then(|n| n.get(&graft_types::NodeId::new(head))) else { return false };
    let NodeTypeRef::Subgraph(sg) = &node.ty else { return false };
    if !walk_to(doc, catalog, &Scope::Subgraph(sg.clone()), &join(prefix, head), tail, depth + 1, out) {
        return false;
    }
    // The target reads the group's inputs: what feeds them runs too.
    upstream(doc, catalog, scope, prefix, depth, links(node).collect(), out)
}

/// The node an engine path names, with the scope it lives in. A path that goes through a node that
/// is not a group (a flow body) names that node.
pub fn resolve<'a>(doc: &'a GraphDoc, path: &str) -> Option<(Scope, graft_types::NodeId, &'a graft_graph::Node)> {
    let mut scope = Scope::Root;
    let mut segments = path.split('/').peekable();
    while let Some(segment) = segments.next() {
        let id = graft_types::NodeId::new(segment);
        let node = doc.scope_nodes(&scope)?.get(&id)?;
        match (&node.ty, segments.peek()) {
            (NodeTypeRef::Subgraph(sg), Some(_)) => scope = Scope::Subgraph(sg.clone()),
            _ => return Some((scope, id, node)),
        }
    }
    None
}

/// The title of the node a path names, as the cards show it.
pub fn title_of(doc: &GraphDoc, catalog: &Catalog, path: &str) -> Option<String> {
    let (_, id, node) = resolve(doc, path)?;
    if let Some(title) = &node.title {
        return Some(title.clone());
    }
    match &node.ty {
        NodeTypeRef::Subgraph(sg) => doc.subgraphs.get(sg).map(|s| s.title.clone()),
        // A node whose plugin is not in use goes by its type, as its card does.
        NodeTypeRef::Plugin { .. } => Some(catalog.resolve(&node.ty).map_or_else(|| node.ty.to_string(), |s| crate::display::title(&s.title))),
    }
    .or_else(|| Some(id.to_string()))
}

/// The id of the node of the current scope that `path` is, or lies inside (a group): the scope's
/// nodes run under `prefixes`.
pub fn locate<'a>(prefixes: &[String], ids: impl Iterator<Item = &'a str>, path: &str) -> Option<&'a str> {
    ids.filter(|id| !id.starts_with('$')).find(|id| {
        prefixes.iter().any(|p| {
            let own = join(p, id);
            path == own || path.strip_prefix(own.as_str()).is_some_and(|rest| rest.starts_with('/'))
        })
    })
}

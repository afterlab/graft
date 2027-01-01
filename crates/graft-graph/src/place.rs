//! Where the value of an input stands in the workflow: an input inside a subgraph may read what its call was given.

use crate::{GraphDoc, Input, Scope, SpecSource, flow_body, node_spec};
use graft_types::{InPortRef, NodeId, NodeTypeRef, PortName, Type};
use std::sync::Arc;

/// A node found by its path in a run.
struct Inside {
    /// The calls around it, the outermost first, and whether the inputs of each are read inside as they are (not those of
    /// a loop or a map).
    calls: Vec<(Scope, NodeId, bool)>,
    scope: Scope,
    node: NodeId,
    /// The last call is a node of a plugin that is a workflow itself: this one. `scope` and `node` are in it.
    plugin: Option<Arc<GraphDoc>>,
}

fn inside(doc: &GraphDoc, specs: &dyn SpecSource, path: &str) -> Option<Inside> {
    // Which element of a map or round of a loop it was does not matter here.
    let parts = path.split('/').filter_map(|part| part.split('[').next());
    let mut parts = parts.peekable();
    let mut at = Inside {
        calls: Vec::new(),
        scope: Scope::Root,
        node: NodeId::new(parts.next()?),
        plugin: None,
    };
    while parts.peek().is_some() {
        if at.plugin.is_some() {
            return None;
        }
        let node = doc.node(&at.scope, &at.node)?;
        let (inner, plain) = match &node.ty {
            NodeTypeRef::Subgraph(id) => (Scope::Subgraph(id.clone()), true),
            ty => match specs.subgraph_node(ty) {
                Some(plugin) => {
                    at.plugin = Some(plugin);
                    (Scope::Root, true)
                }
                None => {
                    // An If names which of its two bodies it is.
                    let prop = match node.props.contains_key("body") {
                        true => "body",
                        false => parts.next()?,
                    };
                    let (id, _) = flow_body(&node.props, prop, &doc.subgraphs).ok()?;
                    (Scope::Subgraph(id), false)
                }
            },
        };
        let call = std::mem::replace(&mut at.node, NodeId::new(parts.next()?));
        let scope = std::mem::replace(&mut at.scope, inner);
        at.calls.push((scope, call, plain));
    }
    Some(at)
}

/// The node of the document at this path of a run (`call_1/words`, `map_1[3]/words`).
pub fn node_at(doc: &GraphDoc, specs: &dyn SpecSource, path: &str) -> Option<(Scope, NodeId)> {
    let at = inside(doc, specs, path)?;
    let found = at.plugin.is_none() && doc.node(&at.scope, &at.node).is_some();
    found.then_some((at.scope, at.node))
}

/// The input of the document that holds what the input `port` of the node at `path` reads: this one, or one of a call
/// around it. None when a link decides it.
pub fn value_place(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    path: &str,
    port: &PortName,
) -> Option<(Scope, InPortRef)> {
    let Inside {
        mut calls,
        mut scope,
        mut node,
        plugin,
    } = inside(doc, specs, path)?;
    let mut port = port.clone();
    if let Some(plugin) = plugin {
        let to = InPortRef { node, port };
        let mut inputs = plugin.interface.inputs.iter();
        port = inputs.find(|i| i.bind.contains(&to))?.port.name.clone();
        (scope, node, _) = calls.pop()?;
    }
    loop {
        match doc.node(&scope, &node)?.inputs.get(&port) {
            Some(Input::Link { from }) if from.node.is_subgraph_inputs() => {
                port = from.port.clone();
                let plain;
                (scope, node, plain) = calls.pop()?;
                if !plain {
                    return None;
                }
            }
            Some(Input::Link { .. }) => return None,
            _ => return Some((scope, InPortRef { node, port })),
        }
    }
}

/// The input a seed recorded for the node at `path` belongs to, when the record does not name it: its only one.
pub fn seed_port(doc: &GraphDoc, specs: &dyn SpecSource, path: &str) -> Option<PortName> {
    let at = inside(doc, specs, path)?;
    let doc = at.plugin.as_deref().unwrap_or(doc);
    let spec = node_spec(doc, specs, &at.scope, &at.node).ok()?;
    let mut seeds = spec
        .inputs
        .iter()
        .filter(|p| p.ty.concrete() == Some(&Type::Seed));
    let first = seeds.next()?;
    seeds.next().is_none().then(|| first.name.clone())
}

#[cfg(test)]
#[path = "place_tests.rs"]
mod tests;

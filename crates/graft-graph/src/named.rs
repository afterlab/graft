//! Named wires: `graft.std` Set and Get. A Set gives the value on its `value` input a name; every Get
//! of that name in the same scope (the graph, or one subgraph: names never cross a subgraph boundary)
//! reads that value. They are editing aids, not nodes that run: the compiler replaces each Get with a
//! direct link from what feeds its Set, so a Set/Get pair compiles exactly as the wire it stands for.
//! The typer gives a Get the type of its Set's value, topology counts Set → Get as a link (cycles), and
//! validation reports an empty or linked name, a name set twice and a Get without a Set.

use crate::{Input, Node, NodeMap};
use graft_types::*;
use std::collections::BTreeMap;

/// The plugin of the Set and Get nodes.
pub const PLUGIN: &str = "graft.std";
/// The port holding the name (a constant).
pub const NAME: &str = "name";
/// The Set's input and the Get's output.
pub const VALUE: &str = "value";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamedKind {
    Set,
    Get,
}

/// Whether a node type is a Set or a Get.
pub fn kind(ty: &NodeTypeRef) -> Option<NamedKind> {
    let NodeTypeRef::Plugin { plugin, name, .. } = ty else {
        return None;
    };
    if plugin.as_str() != PLUGIN {
        return None;
    }
    match name.as_str() {
        "Set" => Some(NamedKind::Set),
        "Get" => Some(NamedKind::Get),
        _ => None,
    }
}

/// A Set's or Get's name: the trimmed constant (empty when unset), `None` when a link feeds it.
pub fn name_of(node: &Node) -> Option<String> {
    match node.inputs.get(&PortName::new(NAME)) {
        None => Some(String::new()),
        Some(Input::Const { value }) => Some(value.as_str().unwrap_or_default().trim().to_owned()),
        Some(Input::Link { .. }) => None,
    }
}

/// The Sets and Gets of one scope by name (only nodes with a usable, non-empty name).
#[derive(Clone, Debug, Default)]
pub struct ScopeWires {
    /// Every Set of each name (more than one is the `named.duplicate` error).
    pub sets: BTreeMap<String, Vec<NodeId>>,
    /// Each Get and the name it reads.
    pub gets: BTreeMap<NodeId, String>,
}

impl ScopeWires {
    pub fn of(nodes: &NodeMap) -> Self {
        let mut out = Self::default();
        for (id, n) in nodes.iter() {
            let (Some(k), Some(name)) = (kind(&n.ty), name_of(n)) else {
                continue;
            };
            if name.is_empty() {
                continue;
            }
            match k {
                NamedKind::Set => out.sets.entry(name).or_default().push(id.clone()),
                NamedKind::Get => {
                    out.gets.insert(id.clone(), name);
                }
            }
        }
        out
    }

    /// The one Set a Get reads (`None`: no Set of its name, or more than one).
    pub fn set_of(&self, get: &NodeId) -> Option<&NodeId> {
        match self.sets.get(self.gets.get(get)?)?.as_slice() {
            [one] => Some(one),
            _ => None,
        }
    }

    /// The Gets that read a name.
    pub fn gets_of<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a NodeId> + 'a {
        self.gets
            .iter()
            .filter(move |(_, n)| n.as_str() == name)
            .map(|(id, _)| id)
    }

    /// The virtual links: (Set, Get) for every Get and every Set of its name.
    pub fn edges(&self) -> Vec<(NodeId, NodeId)> {
        self.gets
            .iter()
            .flat_map(|(get, name)| {
                self.sets
                    .get(name)
                    .into_iter()
                    .flatten()
                    .map(move |set| (set.clone(), get.clone()))
            })
            .collect()
    }
}

//! Copy and paste payloads: nodes, their internal links, layout and the subgraphs they call.

use crate::{GraphDoc, Input, Node, NodeMap, Scope, ScopeLayout, Subgraph};
use graft_types::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) const FRAGMENT_FORMAT: &str = "graft.fragment";

/// Copy/paste payload. JSON on the clipboard; `Paste` remaps ids that collide.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Fragment {
    pub format: String,
    #[schemars(with = "BTreeMap<NodeId, Node>")]
    pub nodes: NodeMap,
    #[serde(default)]
    pub layout: ScopeLayout,
    #[serde(default)]
    pub subgraphs: BTreeMap<SubgraphId, Subgraph>,
    /// Layout of the copied subgraphs, so a paste into another document keeps their arrangement.
    #[serde(default)]
    pub subgraph_layouts: BTreeMap<SubgraphId, ScopeLayout>,
    /// The assets the copied texts and Asset nodes name (`GraphDoc::assets`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub assets: BTreeMap<String, AssetBinding>,
}

impl Fragment {
    pub fn from_json(text: &str) -> Result<Self, String> {
        let f: Self =
            serde_json::from_str(text).map_err(|e| format!("not a Graft fragment: {e}"))?;
        if f.format == FRAGMENT_FORMAT {
            Ok(f)
        } else {
            Err(format!("not a Graft fragment (format {:?})", f.format))
        }
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string(self).expect("fragments always serialise")
    }
}

impl GraphDoc {
    /// Copies nodes of a scope: links between them survive, links from outside are dropped, and the
    /// subgraphs they call (transitively) come along.
    pub(crate) fn copy_fragment(&self, scope: &Scope, ids: &[NodeId]) -> Fragment {
        let set: BTreeSet<&NodeId> = ids.iter().collect();
        let mut nodes = NodeMap::new();
        for id in ids {
            let Some(node) = self.node(scope, id) else {
                continue;
            };
            let mut node = node.clone();
            node.inputs = std::mem::take(&mut node.inputs)
                .into_iter()
                .filter_map(|(port, i)| match i {
                    Input::Link { from } if !set.contains(&from.node) => {
                        crate::parts::left_behind(&port).map(|i| (port, i))
                    }
                    i => Some((port, i)),
                })
                .collect();
            nodes.insert(id.clone(), node);
        }
        let mut layout = ScopeLayout::default();
        if let Some(src) = self.scope_layout(scope) {
            layout.nodes = src
                .nodes
                .iter()
                .filter(|(k, _)| nodes.contains_key(*k))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            for (key, via) in &src.routes {
                let kept = key.parse::<InPortRef>().ok().is_some_and(|to| {
                    nodes.get(&to.node).is_some_and(|n| {
                        n.inputs
                            .get(&to.port)
                            .is_some_and(|i| matches!(i, Input::Link { .. }))
                    })
                });
                if kept {
                    layout.routes.insert(key.clone(), via.clone());
                    layout.reroutes.extend(
                        via.iter()
                            .filter_map(|r| src.reroutes.get(r).map(|p| (r.clone(), *p))),
                    );
                }
            }
        }
        let mut subgraphs = BTreeMap::new();
        let mut pending: Vec<SubgraphId> = nodes
            .values()
            .filter_map(|n| {
                if let NodeTypeRef::Subgraph(s) = &n.ty {
                    Some(s.clone())
                } else {
                    None
                }
            })
            .collect();
        while let Some(id) = pending.pop() {
            if subgraphs.contains_key(&id) {
                continue;
            }
            if let Some(sg) = self.subgraphs.get(&id) {
                pending.extend(sg.nodes.values().filter_map(|n| {
                    if let NodeTypeRef::Subgraph(s) = &n.ty {
                        Some(s.clone())
                    } else {
                        None
                    }
                }));
                subgraphs.insert(id, sg.clone());
            }
        }
        let subgraph_layouts = subgraphs
            .keys()
            .filter_map(|id| {
                self.layout
                    .0
                    .get(id.as_str())
                    .map(|l| (id.clone(), l.clone()))
            })
            .collect();
        let scopes = std::iter::once(&nodes).chain(subgraphs.values().map(|s| &s.nodes));
        let assets = crate::assets::used_in(&self.assets, scopes);
        Fragment {
            assets,
            format: FRAGMENT_FORMAT.to_owned(),
            nodes,
            layout,
            subgraphs,
            subgraph_layouts,
        }
    }
}

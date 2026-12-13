//! Selection: session state outside the document and outside undo.

use crate::{GraphDoc, Scope};
use graft_types::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(
    Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum Item {
    Node(Scope, NodeId),
    Reroute(Scope, RerouteId),
    Frame(Scope, FrameId),
    Link(Scope, InPortRef),
}

impl Item {
    /// True while the thing the item names is still in the document.
    pub(crate) fn exists_in(&self, doc: &GraphDoc) -> bool {
        match self {
            Self::Node(s, id) => doc.node(s, id).is_some(),
            Self::Reroute(s, id) => doc
                .scope_layout(s)
                .is_some_and(|l| l.reroutes.contains_key(id)),
            Self::Frame(s, id) => doc
                .scope_layout(s)
                .is_some_and(|l| l.frames.contains_key(id)),
            Self::Link(s, to) => doc
                .node(s, &to.node)
                .is_some_and(|n| matches!(n.inputs.get(&to.port), Some(crate::Input::Link { .. }))),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "op", content = "items", rename_all = "snake_case")]
pub enum SelectOp {
    Set(Vec<Item>),
    Add(Vec<Item>),
    Remove(Vec<Item>),
    Toggle(Vec<Item>),
    Clear,
    /// Every node, reroute and frame of a scope.
    All(Scope),
}

/// Session state outside the document and outside undo. Undo restores the selection that
/// existed before the undone transaction.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Selection {
    pub items: BTreeSet<Item>,
    pub primary: Option<Item>,
}

impl Selection {
    /// Applies a selection op. Items that are not in the document are ignored, so an agent pointing
    /// at a stale id selects nothing instead of failing.
    pub fn apply(&mut self, op: SelectOp, doc: &GraphDoc) {
        let live = |items: Vec<Item>| {
            items
                .into_iter()
                .filter(|i| i.exists_in(doc))
                .collect::<Vec<_>>()
        };
        match op {
            SelectOp::Set(items) => {
                let items = live(items);
                self.primary = items.last().cloned();
                self.items = items.into_iter().collect();
            }
            SelectOp::Add(items) => {
                for i in live(items) {
                    self.primary = Some(i.clone());
                    self.items.insert(i);
                }
            }
            SelectOp::Remove(items) => {
                for i in &items {
                    self.items.remove(i);
                }
            }
            SelectOp::Toggle(items) => {
                for i in live(items) {
                    if self.items.remove(&i) {
                        continue;
                    }
                    self.primary = Some(i.clone());
                    self.items.insert(i);
                }
            }
            SelectOp::Clear => self.items.clear(),
            SelectOp::All(scope) => {
                self.items = scope_items(doc, &scope);
                self.primary = self.items.iter().next_back().cloned();
            }
        }
        self.fix_primary();
    }

    /// Drops what no longer exists (after a delete, or when undo or redo changes the document).
    pub fn prune(&mut self, doc: &GraphDoc) {
        self.items.retain(|i| i.exists_in(doc));
        self.fix_primary();
    }

    fn fix_primary(&mut self) {
        if self
            .primary
            .as_ref()
            .is_none_or(|p| !self.items.contains(p))
        {
            self.primary = self.items.iter().next_back().cloned();
        }
    }
}

fn scope_items(doc: &GraphDoc, scope: &Scope) -> BTreeSet<Item> {
    let mut items: BTreeSet<Item> = doc
        .scope_nodes(scope)
        .into_iter()
        .flat_map(|n| n.keys())
        .map(|id| Item::Node(scope.clone(), id.clone()))
        .collect();
    if let Some(l) = doc.scope_layout(scope) {
        items.extend(
            l.reroutes
                .keys()
                .map(|id| Item::Reroute(scope.clone(), id.clone())),
        );
        items.extend(
            l.frames
                .keys()
                .map(|id| Item::Frame(scope.clone(), id.clone())),
        );
    }
    items
}

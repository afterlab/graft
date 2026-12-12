//! Node locks (a pinned node refuses moves and deletes) until core's own document field for them
//! lands (requested in the core inbox; `NodeLayout` has no `locked` yet). Until then the locked
//! node ids are kept in the document's metadata extension map (`meta.locked_nodes`, scope →
//! ids), so a lock is saved with the graph and every change is one undoable `SetMeta` transaction.
//! Everything about locks goes through `Editor::locked_nodes` and `Editor::set_locked`, so moving
//! them into core's field later changes this file only.

use leaxer_graph::{Applied, EditError, EditOp, GraphDoc, Scope, Transaction};
use leaxer_types::NodeId;
use serde_json::{Map, Value};
use std::collections::HashSet;

use super::Editor;

/// The metadata key that holds the locks.
const KEY: &str = "locked_nodes";

/// The locked node ids of one scope of a document.
fn locked_in(doc: &GraphDoc, scope: &Scope) -> HashSet<NodeId> {
    let ids = doc.meta.extra.get(KEY).and_then(|v| v.get(scope.to_string())).and_then(Value::as_array);
    ids.into_iter().flatten().filter_map(Value::as_str).map(NodeId::new).collect()
}

impl Editor {
    /// The locked nodes of a scope (read once per projection).
    pub fn locked_nodes(&self, scope: &Scope) -> HashSet<NodeId> {
        locked_in(&self.doc(), scope)
    }

    /// Locks or unlocks nodes of the current scope as one transaction labelled `label`. Ids of
    /// nodes that no longer exist are dropped on the way.
    pub fn set_locked(&mut self, ids: &[NodeId], locked: bool, label: String) -> Result<Applied, EditError> {
        let doc = self.doc();
        let scope = self.scope.clone();
        let mut set = locked_in(&doc, &scope);
        for id in ids {
            if locked {
                set.insert(id.clone());
            } else {
                set.remove(id);
            }
        }
        let mut list: Vec<String> = set.into_iter().filter(|id| doc.node(&scope, id).is_some()).map(|id| id.to_string()).collect();
        list.sort();
        let mut meta = doc.meta.clone();
        let mut all = meta.extra.remove(KEY).and_then(|v| v.as_object().cloned()).unwrap_or_else(Map::new);
        if list.is_empty() {
            all.remove(&scope.to_string());
        } else {
            all.insert(scope.to_string(), Value::from(list));
        }
        if !all.is_empty() {
            meta.extra.insert(KEY.to_owned(), Value::Object(all));
        }
        self.apply(Transaction { ops: vec![EditOp::SetMeta { meta }], label: Some(label), coalesce: None })
    }
}

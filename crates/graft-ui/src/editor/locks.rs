//! Node locks: a pinned node refuses moves and deletes. The lock is core's own document field
//! (`NodeLayout.locked`), so it is saved with the graph, travels with the node, and core refuses
//! edits that would move or delete a locked node (`EditError::Locked`). Everything about locks
//! goes through `Editor::locked_nodes` and `Editor::set_locked`. A document an interim build saved
//! with the locks in `meta.locked_nodes` is migrated by core when the session opens it.

use graft_graph::{Applied, EditError, EditOp, Scope, Transaction};
use graft_types::NodeId;
use std::collections::HashSet;

use super::Editor;

impl Editor {
    /// The locked nodes of a scope (read once per projection).
    pub fn locked_nodes(&self, scope: &Scope) -> HashSet<NodeId> {
        let doc = self.doc();
        doc.scope_layout(scope)
            .into_iter()
            .flat_map(|l| l.nodes.iter())
            .filter(|(_, n)| n.locked)
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Locks or unlocks nodes of the current scope as one transaction labelled `label`.
    pub fn set_locked(
        &mut self,
        ids: &[NodeId],
        locked: bool,
        label: String,
    ) -> Result<Applied, EditError> {
        let op = EditOp::SetNodeLocked {
            scope: self.scope.clone(),
            ids: ids.to_vec(),
            locked,
        };
        self.apply(Transaction {
            ops: vec![op],
            label: Some(label),
            coalesce: None,
        })
    }
}

//! `copy_subgraph`: gives one call of a subgraph a definition of its own.

use super::*;
use graft_types::docfile::copy_title;

/// The subgraphs inside the copy stay shared, as they are between two calls.
pub(super) fn copy_subgraph(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    subgraph: &mut Option<SubgraphId>,
) -> Result<Inverse, EditError> {
    let node = w.node(scope, id)?;
    let NodeTypeRef::Subgraph(old) = &node.ty else {
        return Err(w.bad(format!(
            "{id} is not a call of a subgraph (its type would be @sub/...)"
        )));
    };
    let from = Scope::Subgraph(old.clone());
    w.scope_ok(&from)?;
    let mut copy = w.doc.subgraphs[old].clone();
    if !copy.title.is_empty() {
        let taken = |title: &str| w.doc.subgraphs.values().any(|s| s.title == title);
        copy.title = copy_title(&copy.title, taken);
    }
    let layout = w.doc.scope_layout(&from).cloned().unwrap_or_default();
    let new = super::group::new_subgraph(w, subgraph)?;
    let to = Scope::Subgraph(new.clone());
    let undo = w.snapshot(&[scope.clone(), to.clone()], false);
    w.doc.subgraphs.insert(new.clone(), copy);
    w.doc.layout.0.insert(to.layout_key(), layout);
    w.node_mut(scope, id)?.ty = NodeTypeRef::Subgraph(new);
    Ok(vec![undo])
}

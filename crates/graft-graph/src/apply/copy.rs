//! `copy_subgraph`: gives one call of a subgraph a definition of its own.

use super::*;

pub(super) fn copy_subgraph(
    w: &mut Work,
    _scope: &Scope,
    _id: &NodeId,
    _subgraph: &mut Option<SubgraphId>,
) -> Result<Inverse, EditError> {
    Err(w.bad("copy_subgraph is not built in this version of Graft"))
}

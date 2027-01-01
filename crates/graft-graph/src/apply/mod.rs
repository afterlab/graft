//! Applying one edit op to a working copy of the document and computing its inverse.
//!
//! Every op returns the ops that undo it (applied in the order given); structural edits return a
//! [`EditOp::Restore`] of what they touched. Ops fill in the ids they generate, so the transaction
//! that comes back is the exact one redo must replay.

mod change_sockets;
mod copy;
mod group;
mod interface;
mod layout;
mod links;
mod names;
mod nodes;
mod paste;
mod remap;
mod subgraph;

use crate::typer::Typer;
use crate::*;
use graft_types::*;
use std::collections::BTreeMap;

pub(crate) type Inverse = Vec<EditOp>;

/// The working copy of a transaction in flight.
pub(crate) struct Work<'a> {
    pub doc: GraphDoc,
    pub specs: &'a dyn SpecSource,
    pub models: &'a dyn ModelTypes,
    /// Undo, redo and migrations replay ops that were already validated: skip the semantic checks.
    pub trusted: bool,
    pub index: usize,
    pub id_map: BTreeMap<String, String>,
}

impl<'a> Work<'a> {
    pub fn new(
        doc: GraphDoc,
        specs: &'a dyn SpecSource,
        models: &'a dyn ModelTypes,
        trusted: bool,
    ) -> Self {
        Self {
            doc,
            specs,
            models,
            trusted,
            index: 0,
            id_map: BTreeMap::new(),
        }
    }

    pub(crate) fn typer(&self) -> Typer<'_> {
        Typer::new(&self.doc, self.specs, self.models)
    }

    pub fn bad(&self, reason: impl Into<String>) -> EditError {
        EditError::InvalidOp {
            index: self.index,
            reason: reason.into(),
        }
    }

    pub(crate) fn scope_ok(&self, scope: &Scope) -> Result<(), EditError> {
        if self.doc.has_scope(scope) {
            Ok(())
        } else {
            Err(EditError::UnknownScope {
                scope: scope.clone(),
            })
        }
    }

    pub fn node(&self, scope: &Scope, id: &NodeId) -> Result<&Node, EditError> {
        self.scope_ok(scope)?;
        self.doc
            .node(scope, id)
            .ok_or_else(|| EditError::UnknownNode {
                scope: scope.clone(),
                id: id.clone(),
            })
    }

    pub fn node_mut(&mut self, scope: &Scope, id: &NodeId) -> Result<&mut Node, EditError> {
        self.scope_ok(scope)?;
        self.doc
            .node_mut(scope, id)
            .ok_or_else(|| EditError::UnknownNode {
                scope: scope.clone(),
                id: id.clone(),
            })
    }

    /// Refuses an edit that would move or delete a locked node. Replays (undo, redo) are trusted: they
    /// restore states that were valid when recorded.
    pub(crate) fn unlocked(&self, scope: &Scope, ids: &[NodeId]) -> Result<(), EditError> {
        if self.trusted {
            return Ok(());
        }
        let layout = self.doc.scope_layout(scope);
        match ids.iter().find(|id| {
            layout
                .and_then(|l| l.nodes.get(*id))
                .is_some_and(|l| l.locked)
        }) {
            Some(id) => Err(EditError::Locked {
                scope: scope.clone(),
                id: id.clone(),
            }),
            None => Ok(()),
        }
    }

    /// Records `requested → actual` (or `#<op index> → actual` when the op asked for no id).
    pub fn mapped(&mut self, requested: Option<&str>, actual: &str) {
        let key = requested.map_or_else(|| format!("#{}", self.index), str::to_owned);
        self.id_map.insert(key, actual.to_owned());
    }

    /// The scopes (and optionally the interface) as they are now, for an inverse.
    pub fn snapshot(&self, scopes: &[Scope], with_interface: bool) -> EditOp {
        EditOp::Restore {
            scopes: scopes
                .iter()
                .map(|s| snapshot_scope(&self.doc, s))
                .collect(),
            interface: with_interface.then(|| self.doc.interface.clone()),
        }
    }
}

pub(crate) fn snapshot_scope(doc: &GraphDoc, scope: &Scope) -> ScopeSnapshot {
    let state = doc.scope_nodes(scope).map(|nodes| ScopeContents {
        nodes: nodes.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        layout: doc.scope_layout(scope).cloned().unwrap_or_default(),
        header: match scope {
            Scope::Root => None,
            Scope::Subgraph(id) => doc.subgraphs.get(id).map(|s| SubgraphHeader {
                title: s.title.clone(),
                inputs: s.inputs.clone(),
                outputs: s.outputs.clone(),
                extra: s.extra.clone(),
            }),
        },
    });
    ScopeSnapshot {
        scope: scope.clone(),
        state,
    }
}

/// Puts scopes back as snapshotted; returns the snapshot of what they were (so it inverts itself).
fn restore(w: &mut Work, scopes: &[ScopeSnapshot], interface: &Option<Interface>) -> Inverse {
    let touched: Vec<Scope> = scopes.iter().map(|s| s.scope.clone()).collect();
    let undo = w.snapshot(&touched, interface.is_some());
    for snap in scopes {
        let key = snap.scope.layout_key();
        match (&snap.scope, &snap.state) {
            (Scope::Subgraph(id), None) => {
                w.doc.subgraphs.remove(id);
                w.doc.layout.0.remove(&key);
            }
            (scope, Some(state)) => {
                let nodes: NodeMap = state
                    .nodes
                    .iter()
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                match (scope, &state.header) {
                    (Scope::Root, _) => w.doc.nodes = nodes,
                    (Scope::Subgraph(id), Some(h)) => {
                        w.doc.subgraphs.insert(
                            id.clone(),
                            Subgraph {
                                title: h.title.clone(),
                                inputs: h.inputs.clone(),
                                outputs: h.outputs.clone(),
                                nodes,
                                extra: h.extra.clone(),
                            },
                        );
                    }
                    (Scope::Subgraph(id), None) => {
                        if let Some(sg) = w.doc.subgraphs.get_mut(id) {
                            sg.nodes = nodes;
                        }
                    }
                }
                w.doc.layout.0.insert(key, state.layout.clone());
            }
            (Scope::Root, None) => {}
        }
    }
    if let Some(i) = interface {
        w.doc.interface = i.clone();
    }
    vec![undo]
}

/// Applies one op. `op` is updated in place with the ids that were generated for it.
pub(crate) fn apply_op(w: &mut Work, op: &mut EditOp) -> Result<Inverse, EditError> {
    use EditOp as E;
    if !w.trusted {
        names::complete(w, op);
    }
    match op {
        E::AddNode {
            scope,
            id,
            ty,
            inputs,
            pos,
            title,
            props,
        } => nodes::add_node(w, scope, id, ty, inputs, *pos, title, props),
        E::RemoveNodes {
            scope,
            ids,
            reconnect,
        } => nodes::remove_nodes(w, scope, ids, *reconnect),
        E::Connect { scope, from, to } => links::connect(w, scope, from, to),
        E::Disconnect { scope, to } => links::disconnect(w, scope, to),
        E::SetInput { scope, to, value } => links::set_input(w, scope, to, value),
        E::ResetInput { scope, to } => links::reset_input(w, scope, to),
        E::InsertOnLink {
            scope,
            link,
            id,
            ty,
            pos,
        } => nodes::insert_on_link(w, scope, link, id, ty, *pos),
        E::SetNodeMode { scope, ids, mode } => nodes::set_mode(w, scope, ids, *mode),
        E::SetNodeTitle { scope, id, title } => nodes::set_title(w, scope, id, title),
        E::SetNodeProps { scope, id, props } => nodes::set_props(w, scope, id, props),
        E::ChangeNodeVersion { scope, id, to } => nodes::change_version(w, scope, id, to),
        E::ReplaceNode { scope, id, ty } => nodes::replace_node(w, scope, id, ty),
        E::AddVariadicPort { scope, id, port } => nodes::add_variadic(w, scope, id, port),
        E::RemoveVariadicPort { scope, to } => nodes::remove_variadic(w, scope, to),
        E::MoveNodes { scope, ids, delta } => layout::move_nodes(w, scope, ids, *delta),
        E::SetNodeLayout { scope, id, layout } => layout::set_node_layout(w, scope, id, layout),
        E::SetNodeColor { scope, ids, color } => layout::set_node_color(w, scope, ids, color),
        E::SetNodeLocked { scope, ids, locked } => layout::set_node_locked(w, scope, ids, *locked),
        E::DissolveNodes { scope, ids } => nodes::remove_nodes(w, scope, ids, true),
        E::AddReroute { scope, id, pos } => layout::add_reroute(w, scope, id, *pos),
        E::MoveReroutes { scope, ids, delta } => layout::move_reroutes(w, scope, ids, *delta),
        E::RemoveReroutes { scope, ids } => layout::remove_reroutes(w, scope, ids),
        E::SetRoute { scope, to, via } => layout::set_route(w, scope, to, via),
        E::AddFrame { scope, id, frame } => layout::add_frame(w, scope, id, frame),
        E::UpdateFrame { scope, id, frame } => layout::update_frame(w, scope, id, frame),
        E::RemoveFrames { scope, ids } => layout::remove_frames(w, scope, ids),
        E::AddNote { scope, id, note } => layout::add_note(w, scope, id, note),
        E::UpdateNote { scope, id, note } => layout::update_note(w, scope, id, note),
        E::RemoveNotes { scope, ids } => layout::remove_notes(w, scope, ids),
        E::SetMeta { meta } => Ok(vec![E::SetMeta {
            meta: std::mem::replace(&mut w.doc.meta, meta.clone()),
        }]),
        E::SetViewport { scope, viewport } => layout::set_viewport(w, scope, viewport.clone()),
        E::SetRunCount { count } => layout::set_run_count(w, *count),
        E::SetRequires { plugins } => Ok(vec![E::SetRequires {
            plugins: std::mem::replace(&mut w.doc.requires.plugins, plugins.clone()),
        }]),
        E::SetBank { name, bank } => interface::set_bank(w, name, bank),
        E::BindAsset {
            name,
            id,
            version,
            asset,
        } => interface::bind_asset(w, name, id, *version, asset),
        E::UnbindAsset { name } => interface::unbind_asset(w, name),
        E::ExposeInput { input } => interface::expose_input(w, input),
        E::UnexposeInput { name } => interface::unexpose_input(w, name),
        E::ExposeOutput { output } => interface::expose_output(w, output),
        E::UnexposeOutput { name } => interface::unexpose_output(w, name),
        E::CollapseToSubgraph {
            scope,
            ids,
            subgraph,
            call,
            title,
        } => group::collapse(w, scope, ids, subgraph, call, title),
        E::ExpandSubgraphCall { scope, id, ids } => group::expand(w, scope, id, ids),
        E::SetSubgraphInterface {
            id,
            inputs,
            outputs,
            renamed_inputs,
            renamed_outputs,
        } => subgraph::set_interface(w, id, inputs, outputs, renamed_inputs, renamed_outputs),
        E::RemoveSubgraph { id } => subgraph::remove(w, id),
        E::CopySubgraph {
            scope,
            id,
            subgraph,
        } => copy::copy_subgraph(w, scope, id, subgraph),
        E::ChangeSockets {
            id,
            add_inputs,
            add_outputs,
            rename_inputs,
            rename_outputs,
            remove_inputs,
            remove_outputs,
            order_inputs,
            order_outputs,
        } => change_sockets::change_sockets(
            w,
            id,
            change_sockets::Asked {
                add_inputs,
                add_outputs,
                rename_inputs,
                rename_outputs,
                remove_inputs,
                remove_outputs,
                order_inputs,
                order_outputs,
            },
        ),
        E::Paste {
            scope,
            fragment,
            at,
        } => {
            let inverse = paste::paste(w, scope, fragment, *at)?;
            *at = None; // the resolved fragment already carries its final coordinates
            Ok(inverse)
        }
        E::Restore { scopes, interface } => Ok(restore(w, scopes, interface)),
    }
}

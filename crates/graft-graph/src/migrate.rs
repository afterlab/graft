//! Declarative migrations: a node written against an older major of its type is rewritten with the
//! ops the newer spec declares (`docs/contracts/plugin-manifest.md` §5). No Python runs.

use crate::{GraphDoc, Input, Scope, for_each_node_mut};
use graft_types::*;
use serde_json::Value;

/// Why a node could not be moved to a newer version.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub(crate) enum MigrateError {
    #[error("{target} is an older major than the node's {current}")]
    Downgrade {
        current: NodeTypeRef,
        target: NodeTypeRef,
    },
    #[error("migration retypes the node to {0:?}, which is not a node type")]
    BadRetype(String),
    #[error("node {0} does not exist")]
    MissingNode(NodeId),
}

/// The reference a spec is installed under.
pub fn spec_ref(plugin: &PluginName, spec: &NodeSpec) -> NodeTypeRef {
    NodeTypeRef::Plugin {
        plugin: plugin.clone(),
        version: spec.version,
        name: spec.id.clone(),
    }
}

/// Rewrites one node to `target`: runs every migration step from the node's major up to the target's
/// (ascending), then sets the node's type. A minor change only retypes. Returns the type it had.
pub(crate) fn upgrade_node(
    doc: &mut GraphDoc,
    scope: &Scope,
    id: &NodeId,
    plugin: &PluginName,
    target: &NodeSpec,
) -> Result<NodeTypeRef, MigrateError> {
    let before = doc
        .node(scope, id)
        .ok_or_else(|| MigrateError::MissingNode(id.clone()))?
        .ty
        .clone();
    let new_ref = spec_ref(plugin, target);
    let NodeTypeRef::Plugin { version, .. } = &before else {
        return Ok(before);
    };
    if version.major > target.version.major {
        return Err(MigrateError::Downgrade {
            current: before,
            target: new_ref,
        });
    }
    let mut steps: Vec<&Migration> = target
        .migrations
        .iter()
        .filter(|m| m.from >= version.major && m.from < target.version.major)
        .collect();
    steps.sort_by_key(|m| m.from);
    let mut retyped = None;
    for op in steps.iter().flat_map(|m| &m.ops) {
        match op {
            MigrationOp::RenameInput { from, to } => {
                if let Some(node) = doc.node_mut(scope, id) {
                    let keys: Vec<PortName> = node
                        .inputs
                        .keys()
                        .filter(|k| k.base() == from.as_str())
                        .cloned()
                        .collect();
                    for k in keys {
                        if let Some(v) = node.inputs.remove(&k) {
                            let renamed = k.as_str().replacen(from.as_str(), to.as_str(), 1);
                            node.inputs.insert(PortName::new(renamed), v);
                        }
                    }
                }
            }
            MigrationOp::RenameOutput { from, to } => rename_output(doc, scope, id, from, to),
            MigrationOp::RemoveInput { name } => {
                if let Some(node) = doc.node_mut(scope, id) {
                    node.inputs.retain(|k, _| k.base() != name.as_str());
                }
            }
            MigrationOp::AddInput { name, value } => {
                if let Some(node) = doc.node_mut(scope, id) {
                    node.inputs
                        .entry(name.clone())
                        .or_insert_with(|| Input::Const {
                            value: value.clone(),
                        });
                }
            }
            MigrationOp::MapValue { input, map } => {
                if let Some(Input::Const { value }) = doc
                    .node_mut(scope, id)
                    .and_then(|n| n.inputs.get_mut(input))
                    && let Some(new) = map.get(&value_key(value))
                {
                    *value = new.clone();
                }
            }
            MigrationOp::Retype { to } => {
                retyped = Some(
                    to.parse::<NodeTypeRef>()
                        .map_err(|_| MigrateError::BadRetype(to.clone()))?,
                )
            }
        }
    }
    if let Some(node) = doc.node_mut(scope, id) {
        node.ty = retyped.unwrap_or(new_ref);
    }
    Ok(before)
}

/// Runs migrations for every node whose type has no installed spec of its major but a newer major
/// that declares a way up. Returns `(scope, node, type before)` for each node rewritten.
pub fn migrate_document(
    doc: &mut GraphDoc,
    specs: &dyn crate::SpecSource,
) -> Vec<(Scope, NodeId, NodeTypeRef)> {
    let mut todo = Vec::new();
    for scope in doc.scopes().collect::<Vec<_>>() {
        for (id, node) in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.iter()) {
            let NodeTypeRef::Plugin {
                plugin,
                version,
                name,
            } = &node.ty
            else {
                continue;
            };
            let installed = specs.versions(plugin, name);
            let resolvable = specs.spec(&node.ty).is_some()
                || installed
                    .iter()
                    .any(|s| s.version.major == version.major && s.version.minor >= version.minor);
            if let (false, Some(newest)) = (
                resolvable,
                installed
                    .iter()
                    .filter(|s| s.version.major > version.major)
                    .max_by_key(|s| s.version),
            ) {
                todo.push((scope.clone(), id.clone(), plugin.clone(), newest.clone()));
            }
        }
    }
    todo.into_iter()
        .filter_map(|(scope, id, plugin, spec)| {
            upgrade_node(doc, &scope, &id, &plugin, &spec)
                .ok()
                .map(|from| (scope, id, from))
        })
        .collect()
}

/// The metadata key interim app builds kept node locks in: `{"<scope>": ["n_a", …]}`.
pub const LEGACY_LOCKS_KEY: &str = "locked_nodes";

/// Moves locks an interim build stored in `meta.locked_nodes` into `NodeLayout.locked` (a node
/// without a layout gets one at the origin). Unknown scopes and nodes are dropped. Returns whether the
/// document changed.
pub(crate) fn migrate_layout(doc: &mut GraphDoc) -> bool {
    let Some(legacy) = doc.meta.extra.remove(LEGACY_LOCKS_KEY) else {
        return false;
    };
    let Value::Object(scopes) = legacy else {
        return true;
    };
    for (key, ids) in scopes {
        let scope: Scope = key.parse().unwrap_or(Scope::Root);
        let ids: Vec<NodeId> = ids
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(NodeId::new)
            .collect();
        let present: Vec<NodeId> = ids
            .into_iter()
            .filter(|id| doc.node(&scope, id).is_some())
            .collect();
        for id in present {
            doc.scope_layout_mut(&scope)
                .nodes
                .entry(id)
                .or_default()
                .locked = true;
        }
    }
    true
}

/// Every reference to `node:from` in the scope (links, subgraph outputs, interface outputs) now
/// names `node:to`.
fn rename_output(doc: &mut GraphDoc, scope: &Scope, id: &NodeId, from: &PortName, to: &PortName) {
    let fix = |r: &mut OutPortRef| {
        if &r.node == id && &r.port == from {
            r.port = to.clone();
        }
    };
    if let Some(nodes) = doc.scope_nodes_mut(scope) {
        for_each_node_mut(nodes, |_, n| {
            n.inputs.values_mut().for_each(|i| {
                if let Input::Link { from } = i {
                    fix(from);
                }
            });
        });
    }
    match scope {
        Scope::Root => doc
            .interface
            .outputs
            .iter_mut()
            .for_each(|o| fix(&mut o.from)),
        Scope::Subgraph(sg) => {
            if let Some(sg) = doc.subgraphs.get_mut(sg) {
                sg.outputs
                    .iter_mut()
                    .filter_map(|o| o.from.as_mut())
                    .for_each(fix);
            }
        }
    }
}

/// A `Value` as the key `map_value` looks up (strings as is, other JSON as its text).
pub(crate) fn value_key(v: &Value) -> String {
    v.as_str().map_or_else(|| v.to_string(), str::to_owned)
}

//! What a transaction changed, computed by comparing the document before and after, so no edit op
//! can forget to report something.

use crate::typer::Typer;
use crate::*;
use graft_types::*;
use std::collections::BTreeMap;

type Signature = (Vec<(PortName, Option<Type>)>, Vec<(PortName, Option<Type>)>);

fn signatures(
    doc: &GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
) -> BTreeMap<(Scope, NodeId), Option<Signature>> {
    let typer = Typer::new(doc, specs, models);
    let mut out = BTreeMap::new();
    for scope in doc.scopes() {
        for id in doc.scope_nodes(&scope).into_iter().flat_map(|n| n.keys()) {
            out.insert(
                (scope.clone(), id.clone()),
                typer
                    .typing(&scope, id)
                    .map(|t| (t.inputs.clone(), t.outputs.clone())),
            );
        }
    }
    out
}

fn links_of(doc: &GraphDoc, scope: &Scope) -> std::collections::BTreeSet<(InPortRef, OutPortRef)> {
    doc.links(scope)
        .map(|(to, from)| (to, from.clone()))
        .collect()
}

pub(crate) fn diff(
    before: &GraphDoc,
    after: &GraphDoc,
    specs: &dyn SpecSource,
    models: &dyn ModelTypes,
) -> ChangeSet {
    let mut c = ChangeSet::default();
    let empty = ScopeLayout::default();
    let scopes: std::collections::BTreeSet<Scope> = before.scopes().chain(after.scopes()).collect();
    for scope in &scopes {
        let (b, a) = (before.scope_nodes(scope), after.scope_nodes(scope));
        for (id, node) in a.into_iter().flat_map(|n| n.iter()) {
            let was = b.and_then(|b| b.get(id));
            if was.is_some_and(|old| old.ty != node.ty) {
                c.types_changed.push((scope.clone(), id.clone()));
            }
            match was {
                None => c.nodes_added.push((scope.clone(), id.clone())),
                Some(old) if old.inputs != node.inputs => {
                    let ports: std::collections::BTreeSet<&PortName> =
                        old.inputs.keys().chain(node.inputs.keys()).collect();
                    c.inputs_changed.extend(
                        ports
                            .into_iter()
                            .filter(|p| old.inputs.get(*p) != node.inputs.get(*p))
                            .map(|p| {
                                (
                                    scope.clone(),
                                    InPortRef {
                                        node: id.clone(),
                                        port: p.clone(),
                                    },
                                )
                            }),
                    );
                }
                Some(_) => {}
            }
        }
        for id in b.into_iter().flat_map(|n| n.keys()) {
            if a.is_none_or(|a| !a.contains_key(id)) {
                c.nodes_removed.push((scope.clone(), id.clone()));
            }
        }
        let (lb, la) = (links_of(before, scope), links_of(after, scope));
        c.links_added.extend(
            la.difference(&lb)
                .map(|(to, from)| (scope.clone(), to.clone(), from.clone())),
        );
        c.links_removed.extend(
            lb.difference(&la)
                .map(|(to, from)| (scope.clone(), to.clone(), from.clone())),
        );
        if before.scope_layout(scope).unwrap_or(&empty)
            != after.scope_layout(scope).unwrap_or(&empty)
        {
            c.layout_changed.push(scope.clone());
        }
    }
    let sg_ids: std::collections::BTreeSet<&SubgraphId> = before
        .subgraphs
        .keys()
        .chain(after.subgraphs.keys())
        .collect();
    c.subgraphs_changed = sg_ids
        .into_iter()
        .filter(|id| before.subgraphs.get(*id) != after.subgraphs.get(*id))
        .cloned()
        .collect();
    c.interface_changed = before.interface != after.interface;
    c.meta_changed = before.meta != after.meta
        || before.requires != after.requires
        || before.banks != after.banks
        || before.assets != after.assets;
    if !(c.nodes_added.is_empty()
        && c.nodes_removed.is_empty()
        && c.inputs_changed.is_empty()
        && c.types_changed.is_empty()
        && c.subgraphs_changed.is_empty())
    {
        let (sb, sa) = (
            signatures(before, specs, models),
            signatures(after, specs, models),
        );
        let inferred = sa
            .iter()
            .filter(|(k, v)| sb.get(*k).is_some_and(|old| old != *v))
            .map(|(k, _)| k.clone());
        c.types_changed.extend(inferred);
        c.types_changed.sort();
        c.types_changed.dedup();
    }
    c
}

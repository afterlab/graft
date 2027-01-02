//! What a transaction changed, computed by comparing the document before and after, so no edit op
//! can forget to report something.

use crate::typer::Typer;
use crate::*;
use graft_types::*;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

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

/// A layout without what follows the user around and is no edit.
pub(crate) fn places(layout: Option<&ScopeLayout>) -> ScopeLayout {
    ScopeLayout {
        viewport: None,
        run_count: None,
        ..layout.cloned().unwrap_or_default()
    }
}

/// Each field of a node but its inputs, by name.
fn fields(node: &Node) -> BTreeMap<String, Value> {
    let props = node.props.iter().map(|(k, v)| (format!("props.{k}"), v));
    let all = props.chain(node.extra.iter().map(|(k, v)| (k.clone(), v)));
    let mut out: BTreeMap<String, Value> = all.map(|(k, v)| (k, v.clone())).collect();
    out.insert("type".into(), json!(node.ty));
    out.insert("title".into(), json!(node.title));
    out.insert("mode".into(), json!(node.mode));
    out
}

impl Changes {
    /// What is different in `after`. The inputs of an added node are listed as new; those of a removed one went with it.
    pub fn between(before: &GraphDoc, after: &GraphDoc) -> Self {
        let mut out = Self::default();
        let scopes: BTreeSet<Scope> = before.scopes().chain(after.scopes()).collect();
        let mut layout = false;
        for scope in &scopes {
            let (b, a) = (before.scope_nodes(scope), after.scope_nodes(scope));
            let place = |id: &NodeId, node: &Node| NodePlace {
                scope: scope.clone(),
                node: id.clone(),
                r#type: node.ty.clone(),
            };
            for (id, node) in a.into_iter().flat_map(|n| n.iter()) {
                let old = b.and_then(|b| b.get(id));
                if old == Some(node) {
                    continue;
                }
                match old {
                    None => out.nodes_added.push(place(id, node)),
                    Some(old) => {
                        let (was, is) = (fields(old), fields(node));
                        let names: BTreeSet<&String> = was.keys().chain(is.keys()).collect();
                        let of = |all: &BTreeMap<String, Value>, name: &String| {
                            all.get(name).cloned().unwrap_or_default()
                        };
                        let differ = names.into_iter().filter(|n| was.get(*n) != is.get(*n));
                        out.nodes_changed.extend(differ.map(|name| FieldChange {
                            scope: scope.clone(),
                            node: id.clone(),
                            field: name.clone(),
                            before: of(&was, name),
                            after: of(&is, name),
                        }));
                    }
                }
                let none = BTreeMap::new();
                let old = old.map_or(&none, |n| &n.inputs);
                let ports: BTreeSet<&PortName> = old.keys().chain(node.inputs.keys()).collect();
                let differ = ports.into_iter();
                let differ = differ.filter(|p| old.get(*p) != node.inputs.get(*p));
                out.inputs_changed.extend(differ.map(|port| InputChange {
                    scope: scope.clone(),
                    to: InPortRef {
                        node: id.clone(),
                        port: port.clone(),
                    },
                    before: old.get(port).cloned(),
                    after: node.inputs.get(port).cloned(),
                }));
            }
            let gone = b.into_iter().flat_map(|n| n.iter());
            let gone = gone.filter(|(id, _)| a.is_none_or(|a| !a.contains_key(*id)));
            out.nodes_removed.extend(gone.map(|(id, n)| place(id, n)));
            layout |= places(before.scope_layout(scope)) != places(after.scope_layout(scope));
            if let Scope::Subgraph(id) = scope {
                let head = |doc: &GraphDoc| {
                    let sub = doc.subgraphs.get(id)?.clone();
                    Some((sub.title, sub.inputs, sub.outputs, sub.extra))
                };
                if head(before) != head(after) {
                    out.other.push(id.to_string());
                }
            }
        }
        if before.interface != after.interface {
            out.other.push("interface".into());
        }
        let meta = |d: &GraphDoc| {
            let banks = (d.banks.clone(), d.assets.clone());
            (d.meta.clone(), d.requires.clone(), banks)
        };
        if meta(before) != meta(after) {
            out.other.push("meta".into());
        }
        if layout {
            out.other.push("layout".into());
        }
        out
    }

    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Each node that was added, removed or changed, once.
    pub fn nodes(&self) -> usize {
        let whole = self.nodes_added.iter().chain(&self.nodes_removed);
        let whole = whole.map(|n| (&n.scope, &n.node));
        let fields = self.nodes_changed.iter().map(|n| (&n.scope, &n.node));
        let inputs = self.inputs_changed.iter().map(|i| (&i.scope, &i.to.node));
        let all: BTreeSet<_> = whole.chain(fields).chain(inputs).collect();
        all.len()
    }
}

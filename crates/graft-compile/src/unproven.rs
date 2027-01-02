//! What only a run can show: an index, a condition or the length of a list that a node makes. Nothing here refuses a run;
//! an empty input such an index could pick is a warning.

use crate::State;
use crate::check::Typed;
use crate::flat::{FIn, Flat, Idx};
use crate::unused::{Broken, empty_because};
use graft_graph::{FlowKind, NotRun, Parts, Unproven};
use graft_types::*;
use serde_json::Value;
use std::collections::BTreeSet;

/// Adds one, or its branches to the one that is there for this node (each call of a subgraph finds it again).
pub(crate) fn add(
    st: &mut State,
    flat: &Flat,
    i: Idx,
    port: &PortName,
    why: String,
    would_fail: Vec<String>,
) {
    let o = &flat.nodes[i].origin;
    let port = o.exact.then(|| port.clone());
    let had =
        (st.unproven.iter_mut()).find(|u| u.scope == o.scope && u.node == o.node && u.port == port);
    match had {
        Some(had) => {
            let new: Vec<String> = (would_fail.into_iter())
                .filter(|w| !had.would_fail.contains(w))
                .collect();
            had.would_fail.extend(new);
        }
        None => st.unproven.push(Unproven {
            scope: o.scope.clone(),
            node: o.node.clone(),
            port,
            why,
            would_fail,
        }),
    }
}

/// Where a value of the run comes from; `None` for a constant that stays.
pub(crate) fn source(flat: &Flat, i: Idx, port: &PortName) -> Option<String> {
    match flat.nodes[i].inputs.get(port) {
        Some(FIn::Link(j, _)) => Some(format!("comes from {}", flat.nodes[*j].name())),
        Some(FIn::Param(n)) => Some(format!("comes from the input {n} of the body")),
        _ if flat.choices.get(&i).is_some_and(|c| c.drawn) => {
            Some("is drawn anew in each run".into())
        }
        _ => None,
    }
}

/// The switches and lists of this scope. `failed`: nodes that were to be worked out and could not.
pub(crate) fn find(
    cx: &crate::Ctx<'_>,
    st: &mut State,
    flat: &Flat,
    t: &Typed,
    failed: &BTreeSet<Idx>,
) {
    let broken = Broken::of(&st.diags);
    for &i in t.order.iter().filter(|&&i| flat.nodes[i].alive) {
        let node = &flat.nodes[i];
        let sure = |port: &PortName| matches!(node.inputs.get(port), Some(FIn::Link(j, _)) if failed.contains(j));
        if node.spec.inputs.iter().any(|p| p.lazy) {
            let eager = node.spec.inputs.iter().filter(|p| !p.lazy).map(|p| &p.name);
            let by = eager
                .filter(|p| !sure(p))
                .find_map(|p| Some((p, source(flat, i, p)?)));
            if let Some((port, from)) = by {
                switch(cx, st, flat, i, port, &from, &broken);
            }
        } else if let Some((list, port)) = item_of(node) {
            let long =
                |p: &PortName| matches!(node.inputs.get(p), Some(FIn::Link(..) | FIn::Param(_)));
            if (long(&list) || long(&port)) && !sure(&list) && !sure(&port) {
                let by = if long(&list) { &list } else { &port };
                let from = source(flat, i, by).unwrap_or_default();
                let why = format!(
                    "{by} {from}: whether the list has an item at {port} shows only in the run"
                );
                add(st, flat, i, by, why, Vec::new());
            }
        }
    }
}

/// The list and the position a node takes one item of: a list goes in, and one value of its items comes out.
fn item_of(node: &crate::flat::FNode) -> Option<(PortName, PortName)> {
    let [out] = node.spec.outputs.as_slice() else {
        return None;
    };
    let list = node
        .spec
        .inputs
        .iter()
        .find(|p| matches!(&p.ty, TypeExpr::List(e) if **e == out.ty))?;
    let at = (node.spec.inputs.iter()).find(|p| matches!(p.ty, TypeExpr::Concrete(Type::Int)))?;
    Some((list.name.clone(), at.name.clone()))
}

/// Which input is taken is decided in the run: those that would fail, and a warning for each that holds nothing.
fn switch(
    cx: &crate::Ctx<'_>,
    st: &mut State,
    flat: &Flat,
    i: Idx,
    by: &PortName,
    from: &str,
    broken: &Broken,
) {
    let node = &flat.nodes[i];
    let value = |p: &PortName| {
        let held = node
            .inputs
            .get(p)
            .or_else(|| flat.unread.get(&(i, p.clone())));
        held.filter(|v| !matches!(v, FIn::Const(Value::Null)))
    };
    let mut would_fail = Vec::new();
    for spec in node.spec.inputs.iter().filter(|p| p.lazy) {
        // The positions as the card shows them: an empty one in the document is not in the flat graph.
        let written = (node.origin.exact)
            .then(|| cx.doc.node(&node.origin.scope, &node.origin.node))
            .flatten();
        let held = node.inputs.keys().map(|p| (p, true));
        let parts = match written {
            Some(doc) => Parts::of(doc, spec),
            None => Parts::new(&node.ty, spec, held, None),
        };
        let ports: Vec<(PortName, String)> = match &parts {
            Some(parts) => (parts.shown().into_iter())
                .map(|n| (parts.port(n), parts.label(n)))
                .collect(),
            None if spec.optional => Vec::new(),
            None => vec![(spec.name.clone(), spec.name.to_string())],
        };
        for (port, label) in ports {
            match value(&port) {
                Some(v) if broken.behind(flat, v) => would_fail.push(port.to_string()),
                Some(_) => {}
                // A node that could not be made: its own error tells.
                None if flat
                    .dangling
                    .iter()
                    .any(|d| d.by == node.path && d.port.as_ref() == Some(&port)) =>
                {
                    would_fail.push(port.to_string());
                }
                None => {
                    let because = empty_because(flat, i, &port);
                    let because = because.map(|b| format!(" ({b})")).unwrap_or_default();
                    let msg = format!(
                        "{label} is empty{because}: the run fails if {by}, which {from}, picks it"
                    );
                    st.diags
                        .warn("input.empty", msg, &node.origin, &node.path, Some(&port));
                    would_fail.push(port.to_string());
                }
            }
        }
    }
    let why = format!("{by} {from}: which input is taken is decided in the run");
    add(st, flat, i, by, why, would_fail);
}

/// A flow node whose condition or number of rounds only the run knows. `broken`: its bodies that have errors.
pub(crate) fn flow(st: &mut State, flat: &Flat, i: Idx, kind: FlowKind, broken: Vec<String>) {
    let name = |p: &str| PortName::new(p);
    match kind {
        FlowKind::If => {
            let cond = name("cond");
            if let Some(from) = source(flat, i, &cond) {
                let why = format!("cond {from}: which branch is taken is decided in the run");
                add(st, flat, i, &cond, why, broken);
            }
        }
        FlowKind::Loop => {
            let count = name("count");
            if let Some(from) = source(flat, i, &count) {
                let why = format!("count {from}: how often the body runs is decided in the run");
                add(st, flat, i, &count, why, broken);
            }
        }
        FlowKind::Map => {
            for over in graft_graph::flow::map_over(&flat.nodes[i].props) {
                if let Some(from) = source(flat, i, &over) {
                    let why = format!("{over} {from}: how many items it has shows only in the run");
                    add(st, flat, i, &over, why, broken.clone());
                }
            }
        }
        FlowKind::Retry => {
            let why = "whether an attempt is accepted is decided in the run".to_owned();
            add(st, flat, i, &name("accept"), why, broken);
        }
    }
}

/// The body of an If that a constant leaves out.
pub(crate) fn left_body(st: &mut State, path: String, what: &str) {
    st.parts.off.push(NotRun {
        node: path,
        why: format!("not used now: {what}"),
    });
}

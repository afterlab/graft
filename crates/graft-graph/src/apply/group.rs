//! Group and ungroup: collapse selected nodes into a subgraph call, expand a call back into nodes.

use super::links::{replace_input, unlink};
use super::remap::{Remap, pick};
use super::*;
use crate::sockets::{port_ident, unique_port};
use graft_tokens::{self as tk, Size};
use std::{cmp::Ordering, collections::BTreeSet};

/// True when the root interface (binds, outputs) points at any of these nodes.
fn interface_uses(w: &Work, scope: &Scope, ids: &BTreeSet<NodeId>) -> Option<NodeId> {
    if !scope.is_root() {
        return None;
    }
    let i = &w.doc.interface;
    i.inputs
        .iter()
        .flat_map(|x| x.bind.iter().map(|b| &b.node))
        .chain(i.outputs.iter().map(|o| &o.from.node))
        .find(|n| ids.contains(*n))
        .cloned()
}

/// Where an output socket sits on the canvas, `[node x, socket y]` (geometry from the design tokens: rows
/// below the title band, or the band's middle on a collapsed node); `None` for a node without a position.
fn socket(w: &Work, typer: &Typer, scope: &Scope, r: &OutPortRef) -> Option<[f32; 2]> {
    let l = w.doc.scope_layout(scope)?.nodes.get(&r.node)?;
    let band = tk::size(Size::NodeTitleBand);
    if l.collapsed {
        return Some([l.pos[0], l.pos[1] + band / 2.0]);
    }
    let row = typer
        .typing(scope, &r.node)
        .and_then(|t| t.outputs.iter().position(|(n, _)| n == &r.port))
        .unwrap_or(0);
    Some([
        l.pos[0],
        l.pos[1] + band + (row as f32 + 0.5) * tk::size(Size::NodeRow),
    ])
}

/// The order of sockets top to bottom. Of two at the same height, the wire from further left bends
/// sooner, so it takes the slot further from them (below when the call's inputs are lower, else above).
fn by_socket(a: Option<[f32; 2]>, b: Option<[f32; 2]>, inputs_y: Option<f32>) -> Ordering {
    let key = |s: Option<[f32; 2]>| {
        s.map(|[x, y]| {
            (
                y,
                if inputs_y.is_some_and(|t| y < t) {
                    -x
                } else {
                    x
                },
            )
        })
    };
    key(a).partial_cmp(&key(b)).unwrap_or(Ordering::Equal)
}

/// The id of a subgraph an op makes: the one asked for when it is free, else a new one. The op and the answer have it.
pub(super) fn new_subgraph(
    w: &mut Work,
    asked: &mut Option<SubgraphId>,
) -> Result<SubgraphId, EditError> {
    let id = match asked.clone() {
        Some(s) => {
            if !is_prefixed_id(s.as_str(), "sg_") {
                return Err(w.bad(format!("{s} is not a valid subgraph id (sg_…)")));
            }
            if w.doc.subgraphs.contains_key(&s) {
                return Err(EditError::DuplicateId { id: s.to_string() });
            }
            s
        }
        None => w.doc.fresh_subgraph_id(),
    };
    *asked = Some(id.clone());
    w.id_map
        .insert(format!("#{}:subgraph", w.index), id.to_string());
    Ok(id)
}

pub(super) fn collapse(
    w: &mut Work,
    scope: &Scope,
    ids: &[NodeId],
    subgraph: &mut Option<SubgraphId>,
    call: &mut Option<NodeId>,
    title: &str,
) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    let set: BTreeSet<NodeId> = ids.iter().cloned().collect();
    if set.is_empty() {
        return Err(w.bad("select at least one node to convert to a subgraph"));
    }
    for id in &set {
        w.node(scope, id)?;
    }
    if let Some(n) = interface_uses(w, scope, &set) {
        return Err(w.bad(format!(
            "{n} is exposed by the graph interface; unexpose it before converting it to a subgraph"
        )));
    }

    // Boundary: one subgraph input per distinct outside source, one output per used inner port.
    let mut inputs: Vec<(OutPortRef, InterfacePort)> = Vec::new();
    let mut outputs: Vec<SubgraphOutput> = Vec::new();
    {
        let typer = w.typer();
        let unresolved = |r: &OutPortRef| {
            w.bad(format!("the type of {r} is not resolved yet, so the subgraph cannot be typed; connect its inputs first"))
        };
        for id in &set {
            for (port, input) in w
                .doc
                .node(scope, id)
                .into_iter()
                .flat_map(|n| n.inputs.iter())
            {
                let Input::Link { from } = input else {
                    continue;
                };
                if set.contains(&from.node) || inputs.iter().any(|(r, _)| r == from) {
                    continue;
                }
                let ty = typer
                    .output_type(scope, from)
                    .ok_or_else(|| unresolved(from))?;
                let taken: Vec<PortName> = inputs.iter().map(|(_, p)| p.name.clone()).collect();
                let name = unique_port(
                    |n| taken.iter().any(|t| t.as_str() == n),
                    &port_ident(port.base()),
                );
                inputs.push((
                    from.clone(),
                    InterfacePort {
                        name,
                        ty: TypeExpr::Concrete(ty),
                        default: None,
                        label: None,
                        widget: None,
                        constraints: Constraints::default(),
                        group: None,
                        aliases: Vec::new(),
                        extra: Extra::new(),
                    },
                ));
            }
            for (to, port) in w.doc.consumers(scope, id) {
                let src = OutPortRef {
                    node: id.clone(),
                    port,
                };
                if set.contains(&to.node) || outputs.iter().any(|o| o.from.as_ref() == Some(&src)) {
                    continue;
                }
                let ty = typer
                    .output_type(scope, &src)
                    .ok_or_else(|| unresolved(&src))?;
                let taken: Vec<PortName> = outputs.iter().map(|o| o.name.clone()).collect();
                outputs.push(SubgraphOutput {
                    name: unique_port(
                        |n| taken.iter().any(|t| t.as_str() == n),
                        &port_ident(src.port.as_str()),
                    ),
                    ty: TypeExpr::Concrete(ty),
                    label: None,
                    from: Some(src),
                    extra: Extra::new(),
                });
            }
        }
        // Ports run top to bottom in the order of the sockets they replace, so the call's wires do not cross.
        // The call sits at the centre of the selection; its input rows follow its output rows.
        let tops: Vec<f32> = set
            .iter()
            .filter_map(|id| w.doc.scope_layout(scope)?.nodes.get(id))
            .map(|l| l.pos[1])
            .collect();
        let row =
            |n: usize| tk::size(Size::NodeTitleBand) + (n as f32 + 0.5) * tk::size(Size::NodeRow);
        let inputs_y = (!tops.is_empty())
            .then(|| tops.iter().sum::<f32>() / tops.len() as f32 + row(outputs.len()));
        let at = |r: &OutPortRef| socket(w, &typer, scope, r);
        inputs.sort_by(|a, b| by_socket(at(&a.0), at(&b.0), inputs_y));
        let of = |o: &SubgraphOutput| o.from.as_ref().and_then(&at);
        outputs.sort_by(|a, b| by_socket(of(a), of(b), None));
    }

    let sg_id = new_subgraph(w, subgraph)?;
    let call_id = match call.clone() {
        Some(c) => {
            if !NodeId::is_valid(c.as_str()) || set.contains(&c) {
                return Err(w.bad(format!("{c} is not a valid id for the call node")));
            }
            if w.doc.node(scope, &c).is_some() {
                return Err(EditError::DuplicateId { id: c.to_string() });
            }
            w.mapped(Some(c.as_str()), c.as_str());
            c
        }
        None => {
            let c = w.doc.fresh_node_id(scope);
            w.mapped(None, c.as_str());
            c
        }
    };
    *call = Some(call_id.clone());
    let undo = w.snapshot(&[scope.clone(), Scope::Subgraph(sg_id.clone())], false);

    // Inner nodes keep their ids; outside sources are replaced by `$in:<name>`.
    let keep = Remap {
        nodes: set.iter().map(|id| (id.clone(), id.clone())).collect(),
        ..Remap::default()
    };
    let inner = keep.nodes(
        w.doc
            .scope_nodes(scope)
            .into_iter()
            .flat_map(|n| n.iter())
            .filter(|(id, _)| set.contains(*id)),
        |from| {
            let (_, p) = inputs.iter().find(|(r, _)| r == from)?;
            Some(Input::Link {
                from: OutPortRef {
                    node: NodeId::new(NodeId::SUBGRAPH_INPUTS),
                    port: p.name.clone(),
                },
            })
        },
    );
    // Layout and routes that stay inside move along; the call sits at the centre of what it replaced.
    let mut inner_layout = ScopeLayout::default();
    let outer = w.doc.scope_layout_mut(scope);
    let mut centre = Vec::new();
    for id in &set {
        if let Some(l) = outer.nodes.remove(id) {
            centre.push(l.pos);
            inner_layout.nodes.insert(id.clone(), l);
        }
    }
    let route_keys: Vec<String> = outer
        .routes
        .keys()
        .filter(|k| {
            k.split(':')
                .next()
                .is_some_and(|n| set.contains(&NodeId::new(n)))
        })
        .cloned()
        .collect();
    for key in route_keys {
        let via = outer.routes.remove(&key).unwrap_or_default();
        let internal = key
            .parse::<InPortRef>()
            .ok()
            .and_then(|to| {
                inner
                    .get(&to.node)
                    .and_then(|n| n.inputs.get(&to.port).cloned())
            })
            .is_some_and(|i| matches!(i, Input::Link { from } if set.contains(&from.node)));
        if internal {
            for r in &via {
                if let Some(p) = outer.reroutes.remove(r) {
                    inner_layout.reroutes.insert(r.clone(), p);
                }
            }
            inner_layout.routes.insert(key, via);
        }
    }
    let at = (!centre.is_empty()).then(|| {
        let n = centre.len() as f32;
        [
            centre.iter().map(|p| p[0]).sum::<f32>() / n,
            centre.iter().map(|p| p[1]).sum::<f32>() / n,
        ]
    });

    // The call node replaces them in the scope.
    let call_inputs = inputs
        .iter()
        .map(|(from, p)| (p.name.clone(), Input::Link { from: from.clone() }))
        .collect();
    let consumers: Vec<(InPortRef, OutPortRef)> = outputs
        .iter()
        .filter_map(|o| Some((o, o.from.as_ref()?)))
        .flat_map(|(o, src)| {
            w.doc
                .consumers(scope, &src.node)
                .into_iter()
                .filter(|(to, port)| *port == src.port && !set.contains(&to.node))
                .map(|(to, _)| {
                    (
                        to,
                        OutPortRef {
                            node: call_id.clone(),
                            port: o.name.clone(),
                        },
                    )
                })
        })
        .collect();
    if let Some(nodes) = w.doc.scope_nodes_mut(scope) {
        for id in &set {
            nodes.remove(id);
        }
        nodes.insert(
            call_id.clone(),
            Node {
                ty: NodeTypeRef::Subgraph(sg_id.clone()),
                inputs: call_inputs,
                title: None,
                mode: NodeMode::Active,
                props: BTreeMap::new(),
                extra: BTreeMap::new(),
            },
        );
    }
    for (to, from) in consumers {
        replace_input(w, scope, &to, Some(Input::Link { from }))?;
    }
    if let Some(pos) = at {
        w.doc.scope_layout_mut(scope).nodes.insert(
            call_id,
            NodeLayout {
                pos,
                ..NodeLayout::default()
            },
        );
    }
    w.doc.subgraphs.insert(
        sg_id.clone(),
        Subgraph {
            title: title.to_owned(),
            inputs: inputs.into_iter().map(|(_, p)| p).collect(),
            outputs,
            nodes: inner,
            extra: Extra::new(),
        },
    );
    w.doc.layout.0.insert(sg_id.to_string(), inner_layout);
    Ok(vec![undo])
}

pub(super) fn expand(
    w: &mut Work,
    scope: &Scope,
    id: &NodeId,
    ids: &mut BTreeMap<NodeId, NodeId>,
) -> Result<Inverse, EditError> {
    let call = w.node(scope, id)?.clone();
    let NodeTypeRef::Subgraph(sg_id) = &call.ty else {
        return Err(w.bad(format!("{id} is not a subgraph call")));
    };
    let sg = w
        .doc
        .subgraphs
        .get(sg_id)
        .cloned()
        .ok_or_else(|| EditError::UnknownScope {
            scope: Scope::Subgraph(sg_id.clone()),
        })?;
    if let Some(n) = interface_uses(w, scope, &BTreeSet::from([id.clone()])) {
        return Err(w.bad(format!(
            "{n} is exposed by the graph interface; unexpose it before unpacking the subgraph"
        )));
    }
    let undo = w.snapshot(std::slice::from_ref(scope), false);
    let consumers = w.doc.consumers(scope, id);
    let call_pos = w
        .doc
        .scope_layout(scope)
        .and_then(|l| l.nodes.get(id))
        .map(|l| l.pos);
    let inner_layout = w
        .doc
        .scope_layout(&Scope::Subgraph(sg_id.clone()))
        .cloned()
        .unwrap_or_default();
    if let Some(nodes) = w.doc.scope_nodes_mut(scope) {
        nodes.remove(id);
    }
    w.doc.scope_layout_mut(scope).nodes.remove(id);

    // Inner ids stay when free, else they are regenerated; reroutes and frames of the body come along
    // (the subgraph keeps its own copy for other calls), colliding ones renamed deterministically so a
    // redo reproduces them.
    let mut taken: BTreeSet<String> = w
        .doc
        .scope_nodes(scope)
        .into_iter()
        .flat_map(|n| n.keys().map(|k| k.to_string()))
        .collect();
    let mut remap = Remap::default();
    for old in sg.nodes.keys() {
        let new = match ids.get(old) {
            Some(wanted)
                if !NodeId::is_valid(wanted.as_str()) || taken.contains(wanted.as_str()) =>
            {
                return Err(w.bad(format!(
                    "{wanted} cannot be used for {old}: it is not a valid id or already exists"
                )));
            }
            Some(wanted) => wanted.clone(),
            None => NodeId::new(pick("n_", old.as_str(), &mut taken, true)),
        };
        taken.insert(new.to_string());
        remap.nodes.insert(old.clone(), new);
    }
    *ids = remap.nodes.clone();
    let (taken_r, taken_f) = w
        .doc
        .scope_layout(scope)
        .map(|l| {
            (
                l.reroutes.keys().map(ToString::to_string).collect(),
                l.frames.keys().map(ToString::to_string).collect(),
            )
        })
        .unwrap_or_default();
    remap.reroutes = stable_ids(
        "r_",
        inner_layout.reroutes.keys().cloned(),
        taken_r,
        RerouteId::new,
    );
    remap.frames = stable_ids(
        "f_",
        inner_layout.frames.keys().cloned(),
        taken_f,
        FrameId::new,
    );
    remap.delta = call_pos
        .map(|p| {
            let pts: Vec<[f32; 2]> = inner_layout.nodes.values().map(|l| l.pos).collect();
            let n = pts.len().max(1) as f32;
            [
                p[0] - pts.iter().map(|q| q[0]).sum::<f32>() / n,
                p[1] - pts.iter().map(|q| q[1]).sum::<f32>() / n,
            ]
        })
        .unwrap_or([0.0, 0.0]);

    // `$in` links take what fed the call (or the port's default).
    let port_default = |name: &PortName| {
        sg.inputs
            .iter()
            .find(|p| &p.name == name)
            .and_then(|p| p.default.clone())
    };
    let nodes = remap.nodes(sg.nodes.iter(), |from| {
        if !from.node.is_subgraph_inputs() {
            return None;
        }
        call.inputs.get(&from.port).cloned().or_else(|| {
            Some(Input::Const {
                value: port_default(&from.port)?,
            })
        })
    });
    let mut layout = remap.layout(&inner_layout, &nodes);
    // A link fed through the call keeps the call input's reroutes in front of its inner ones.
    let prefix = format!("{id}:");
    let layout_mut = w.doc.scope_layout_mut(scope);
    let call_routes: BTreeMap<String, Vec<RerouteId>> = layout_mut
        .routes
        .extract_if(.., |k, _| k.starts_with(&prefix))
        .collect();
    for (old, node) in sg.nodes.iter() {
        for (port, input) in &node.inputs {
            let Input::Link { from } = input else {
                continue;
            };
            let new = InPortRef {
                node: remap.nodes[old].clone(),
                port: port.clone(),
            };
            let Some(via) = call_routes.get(
                &InPortRef {
                    node: id.clone(),
                    port: from.port.clone(),
                }
                .to_string(),
            ) else {
                continue;
            };
            if from.node.is_subgraph_inputs()
                && matches!(
                    nodes.get(&new.node).and_then(|n| n.inputs.get(port)),
                    Some(Input::Link { .. })
                )
            {
                layout
                    .routes
                    .entry(new.to_string())
                    .or_default()
                    .splice(0..0, via.iter().cloned());
            }
        }
    }
    layout_mut.nodes.extend(layout.nodes);
    layout_mut.reroutes.extend(layout.reroutes);
    layout_mut.frames.extend(layout.frames);
    layout_mut.routes.extend(layout.routes);
    if let Some(dst) = w.doc.scope_nodes_mut(scope) {
        for (k, v) in nodes {
            dst.insert(k, v);
        }
    }
    // Consumers of the call's outputs are fed by the inner ports, or by what fed the call where the
    // subgraph passes an input straight through.
    for (to, port) in consumers {
        let from = sg
            .outputs
            .iter()
            .find(|o| o.name == port)
            .and_then(|o| o.from.as_ref());
        let inner = from.and_then(|from| {
            if from.node.is_subgraph_inputs() {
                let passed = call.inputs.get(&from.port).cloned();
                return passed.or_else(|| {
                    Some(Input::Const {
                        value: port_default(&from.port)?,
                    })
                });
            }
            let from = OutPortRef {
                node: remap.nodes.get(&from.node)?.clone(),
                port: from.port.clone(),
            };
            Some(Input::Link { from })
        });
        match inner {
            Some(input) => replace_input(w, scope, &to, Some(input))?,
            None => unlink(w, scope, &to)?,
        };
    }
    Ok(vec![undo])
}

/// Each id kept when free, else renamed by [`stable_id`]; the new ids are taken as they are given.
fn stable_ids<K: Ord + ToString>(
    prefix: &str,
    olds: impl Iterator<Item = K>,
    mut taken: BTreeSet<String>,
    make: impl Fn(String) -> K,
) -> BTreeMap<K, K> {
    olds.map(|old| {
        let new = stable_id(prefix, &old.to_string(), |s| taken.contains(s));
        taken.insert(new.clone());
        (old, make(new))
    })
    .collect()
}

/// `old` when free, else a fresh id derived from it (no randomness).
fn stable_id(prefix: &str, old: &str, taken: impl Fn(&str) -> bool) -> String {
    if !taken(old) {
        return old.to_owned();
    }
    let mut seed = old.bytes().fold(0x811c_9dc5_u32, |h, b| {
        (h ^ u32::from(b)).wrapping_mul(0x0100_0193)
    });
    fresh_id(
        prefix,
        || {
            seed = seed.wrapping_add(0x9e37_79b9);
            seed
        },
        taken,
    )
}

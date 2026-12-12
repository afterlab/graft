//! Group and ungroup: collapse selected nodes into a subgraph call, expand a call back into nodes.

use super::*;
use std::collections::BTreeSet;

fn port_ident(s: &str) -> String {
    let t: String =
        s.trim_start_matches('$').chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    if t.starts_with(|c: char| c.is_ascii_lowercase()) { t } else { format!("p_{t}") }
}

fn unique(taken: &[PortName], base: String) -> PortName {
    let mut name = PortName::new(&base);
    let mut n = 2;
    while taken.contains(&name) {
        name = PortName::new(format!("{base}_{n}"));
        n += 1;
    }
    name
}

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
        return Err(w.bad(format!("{n} is exposed by the graph interface; unexpose it before converting it to a subgraph")));
    }

    // Boundary: one subgraph input per distinct outside source, one output per used inner port.
    let mut inputs: Vec<(OutPortRef, InterfacePort)> = Vec::new();
    let mut outputs: Vec<SubgraphOutput> = Vec::new();
    {
        let typer = w.typer();
        let unresolved =
            |r: &OutPortRef| w.bad(format!("the type of {r} is not resolved yet, so the subgraph cannot be typed; connect its inputs first"));
        for id in &set {
            for (port, input) in w.doc.node(scope, id).into_iter().flat_map(|n| n.inputs.iter()) {
                let Input::Link { from } = input else { continue };
                if set.contains(&from.node) || inputs.iter().any(|(r, _)| r == from) {
                    continue;
                }
                let ty = typer.output_type(scope, from).ok_or_else(|| unresolved(from))?;
                let taken: Vec<PortName> = inputs.iter().map(|(_, p)| p.name.clone()).collect();
                let name = unique(&taken, port_ident(port.base()));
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
                    },
                ));
            }
            for (to, port) in w.doc.consumers(scope, id) {
                let src = OutPortRef { node: id.clone(), port };
                if set.contains(&to.node) || outputs.iter().any(|o| o.from == src) {
                    continue;
                }
                let ty = typer.output_type(scope, &src).ok_or_else(|| unresolved(&src))?;
                let taken: Vec<PortName> = outputs.iter().map(|o| o.name.clone()).collect();
                outputs.push(SubgraphOutput {
                    name: unique(&taken, port_ident(src.port.as_str())),
                    ty: TypeExpr::Concrete(ty),
                    from: src,
                });
            }
        }
    }

    let sg_id = match subgraph.clone() {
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
    *subgraph = Some(sg_id.clone());
    w.id_map.insert(format!("#{}:subgraph", w.index), sg_id.to_string());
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

    // Inner nodes: outside sources are replaced by `$in:<name>`.
    let mut inner = NodeMap::new();
    for id in &set {
        let mut node = w.node(scope, id)?.clone();
        for input in node.inputs.values_mut() {
            if let Input::Link { from } = input
                && let Some((_, p)) = inputs.iter().find(|(r, _)| r == &*from)
            {
                *from = OutPortRef { node: NodeId::new(NodeId::SUBGRAPH_INPUTS), port: p.name.clone() };
            }
        }
        inner.insert(id.clone(), node);
    }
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
    let route_keys: Vec<String> =
        outer.routes.keys().filter(|k| k.split(':').next().is_some_and(|n| set.contains(&NodeId::new(n)))).cloned().collect();
    for key in route_keys {
        let via = outer.routes.remove(&key).unwrap_or_default();
        let internal = key
            .parse::<InPortRef>()
            .ok()
            .and_then(|to| inner.get(&to.node).and_then(|n| n.inputs.get(&to.port).cloned()))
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
        [centre.iter().map(|p| p[0]).sum::<f32>() / n, centre.iter().map(|p| p[1]).sum::<f32>() / n]
    });

    // The call node replaces them in the scope.
    let call_inputs = inputs.iter().map(|(from, p)| (p.name.clone(), Input::Link { from: from.clone() })).collect();
    let consumers: Vec<(InPortRef, OutPortRef)> = outputs
        .iter()
        .flat_map(|o| {
            w.doc
                .consumers(scope, &o.from.node)
                .into_iter()
                .filter(|(to, port)| *port == o.from.port && !set.contains(&to.node))
                .map(|(to, _)| (to, OutPortRef { node: call_id.clone(), port: o.name.clone() }))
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
        if let Some(n) = w.doc.node_mut(scope, &to.node) {
            n.inputs.insert(to.port, Input::Link { from });
        }
    }
    if let Some(pos) = at {
        w.doc.scope_layout_mut(scope).nodes.insert(call_id, NodeLayout { pos, ..NodeLayout::default() });
    }
    w.doc.subgraphs.insert(
        sg_id.clone(),
        Subgraph { title: title.to_owned(), inputs: inputs.into_iter().map(|(_, p)| p).collect(), outputs, nodes: inner },
    );
    w.doc.layout.0.insert(sg_id.to_string(), inner_layout);
    Ok(vec![undo])
}

pub(super) fn expand(w: &mut Work, scope: &Scope, id: &NodeId, ids: &mut BTreeMap<NodeId, NodeId>) -> Result<Inverse, EditError> {
    let call = w.node(scope, id)?.clone();
    let NodeTypeRef::Subgraph(sg_id) = &call.ty else { return Err(w.bad(format!("{id} is not a subgraph call"))) };
    let sg = w.doc.subgraphs.get(sg_id).cloned().ok_or_else(|| EditError::UnknownScope { scope: Scope::Subgraph(sg_id.clone()) })?;
    if let Some(n) = interface_uses(w, scope, &BTreeSet::from([id.clone()])) {
        return Err(w.bad(format!("{n} is exposed by the graph interface; unexpose it before unpacking the subgraph")));
    }
    let undo = w.snapshot(std::slice::from_ref(scope), false);
    let consumers = w.doc.consumers(scope, id);
    let call_pos = w.doc.scope_layout(scope).and_then(|l| l.nodes.get(id)).map(|l| l.pos);
    let inner_layout = w.doc.scope_layout(&Scope::Subgraph(sg_id.clone())).cloned().unwrap_or_default();
    if let Some(nodes) = w.doc.scope_nodes_mut(scope) {
        nodes.remove(id);
    }
    w.doc.scope_layout_mut(scope).nodes.remove(id);

    // Inner ids stay when free, else they are regenerated.
    let mut taken: BTreeSet<String> = w.doc.scope_nodes(scope).into_iter().flat_map(|n| n.keys().map(|k| k.to_string())).collect();
    let mut map: BTreeMap<NodeId, NodeId> = BTreeMap::new();
    for old in sg.nodes.keys() {
        let new = match ids.get(old) {
            Some(wanted) if !NodeId::is_valid(wanted.as_str()) || taken.contains(wanted.as_str()) => {
                return Err(w.bad(format!("{wanted} cannot be used for {old}: it is not a valid id or already exists")));
            }
            Some(wanted) => wanted.clone(),
            None if !taken.contains(old.as_str()) => old.clone(),
            None => NodeId::new(fresh_id("n_", random_u32, |s| taken.contains(s))),
        };
        taken.insert(new.to_string());
        map.insert(old.clone(), new);
    }
    *ids = map.clone();
    let mut moved: Vec<(InPortRef, InPortRef, Option<PortName>)> = Vec::new();
    let port_default = |name: &PortName| sg.inputs.iter().find(|p| &p.name == name).and_then(|p| p.default.clone());
    for (old, node) in sg.nodes.iter() {
        let mut node = node.clone();
        node.inputs = node
            .inputs
            .into_iter()
            .filter_map(|(port, input)| {
                let (input, fed_by) = match input {
                    Input::Link { from } if from.node.is_subgraph_inputs() => match call.inputs.get(&from.port) {
                        Some(i) => (i.clone(), Some(from.port)),
                        None => (Input::Const { value: port_default(&from.port)? }, None),
                    },
                    Input::Link { from } => {
                        (Input::Link { from: OutPortRef { node: map.get(&from.node)?.clone(), port: from.port } }, None)
                    }
                    c => (c, None),
                };
                if matches!(input, Input::Link { .. }) {
                    moved.push((
                        InPortRef { node: old.clone(), port: port.clone() },
                        InPortRef { node: map[old].clone(), port: port.clone() },
                        fed_by,
                    ));
                }
                Some((port, input))
            })
            .collect();
        if let Some(nodes) = w.doc.scope_nodes_mut(scope) {
            nodes.insert(map[old].clone(), node);
        }
    }
    // Consumers of the call's outputs are fed by the inner ports.
    for (to, port) in consumers {
        let inner = sg
            .outputs
            .iter()
            .find(|o| o.name == port)
            .and_then(|o| Some(OutPortRef { node: map.get(&o.from.node)?.clone(), port: o.from.port.clone() }));
        if let Some(n) = w.doc.node_mut(scope, &to.node) {
            match inner {
                Some(from) => n.inputs.insert(to.port, Input::Link { from }),
                None => n.inputs.remove(&to.port),
            };
        }
    }
    let shift = call_pos.map(|p| {
        let pts: Vec<[f32; 2]> = inner_layout.nodes.values().map(|l| l.pos).collect();
        let n = pts.len().max(1) as f32;
        [p[0] - pts.iter().map(|q| q[0]).sum::<f32>() / n, p[1] - pts.iter().map(|q| q[1]).sum::<f32>() / n]
    });
    let layout = w.doc.scope_layout_mut(scope);
    let at = |p: [f32; 2]| shift.map_or(p, |s| [p[0] + s[0], p[1] + s[1]]);
    for (old, mut l) in inner_layout.nodes {
        l.pos = at(l.pos);
        if let Some(new) = map.get(&old) {
            layout.nodes.insert(new.clone(), l);
        }
    }
    // Reroutes and frames of the body come along (the subgraph keeps its own copy for other calls).
    // Colliding ids are regenerated deterministically, so a redo reproduces them.
    let prefix = format!("{id}:");
    let call_routes: BTreeMap<String, Vec<RerouteId>> =
        layout.routes.extract_if(.., |k, _| k.starts_with(&prefix)).collect();
    let mut reroute_map: BTreeMap<RerouteId, RerouteId> = BTreeMap::new();
    for (old, pos) in inner_layout.reroutes {
        let new = RerouteId::new(stable_id("r_", old.as_str(), |s| layout.reroutes.contains_key(&RerouteId::new(s))));
        layout.reroutes.insert(new.clone(), at(pos));
        reroute_map.insert(old, new);
    }
    for (old, mut frame) in inner_layout.frames {
        let new = FrameId::new(stable_id("f_", old.as_str(), |s| layout.frames.contains_key(&FrameId::new(s))));
        let [x, y] = at([frame.rect[0], frame.rect[1]]);
        frame.rect = [x, y, frame.rect[2], frame.rect[3]];
        layout.frames.insert(new, frame);
    }
    for (old_dest, new_dest, fed_by) in moved {
        let mut via: Vec<RerouteId> = fed_by
            .and_then(|p| call_routes.get(&InPortRef { node: id.clone(), port: p }.to_string()))
            .cloned()
            .unwrap_or_default();
        via.extend(inner_layout.routes.get(&old_dest.to_string()).into_iter().flatten().filter_map(|r| reroute_map.get(r).cloned()));
        if !via.is_empty() {
            layout.routes.insert(new_dest.to_string(), via);
        }
    }
    Ok(vec![undo])
}

/// `old` when free, else a fresh id derived from it (no randomness).
fn stable_id(prefix: &str, old: &str, taken: impl Fn(&str) -> bool) -> String {
    if !taken(old) {
        return old.to_owned();
    }
    let mut seed = old.bytes().fold(0x811c_9dc5_u32, |h, b| (h ^ u32::from(b)).wrapping_mul(0x0100_0193));
    fresh_id(prefix, || {
        seed = seed.wrapping_add(0x9e37_79b9);
        seed
    }, taken)
}

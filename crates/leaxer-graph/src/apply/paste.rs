//! Paste a fragment: ids that collide are remapped, outside links dropped, coordinates moved.

use super::*;
use std::collections::BTreeSet;

/// `wanted` when it is valid and free, else a fresh generated id; either way it is now taken.
fn pick(prefix: &str, wanted: &str, taken: &mut BTreeSet<String>, valid: bool) -> String {
    let id = if valid && !taken.contains(wanted) { wanted.to_owned() } else { fresh_id(prefix, random_u32, |s| taken.contains(s)) };
    taken.insert(id.clone());
    id
}

fn top_left(f: &Fragment) -> Option<[f32; 2]> {
    let pts = f
        .layout
        .nodes
        .values()
        .map(|l| l.pos)
        .chain(f.layout.reroutes.values().copied())
        .chain(f.layout.frames.values().map(|fr| [fr.rect[0], fr.rect[1]]));
    pts.reduce(|a, b| [a[0].min(b[0]), a[1].min(b[1])])
}

pub(super) fn paste(w: &mut Work, scope: &Scope, fragment: &mut Fragment, at: Option<[f32; 2]>) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    if fragment.format != crate::FRAGMENT_FORMAT {
        return Err(w.bad(format!("not a Leaxer fragment (format {:?})", fragment.format)));
    }
    // Subgraphs: same id and same content is reused, a clash gets a new id.
    let mut sg_map: BTreeMap<SubgraphId, SubgraphId> = BTreeMap::new();
    let mut taken_sg: BTreeSet<String> = w.doc.subgraphs.keys().map(ToString::to_string).collect();
    for (id, sg) in &fragment.subgraphs {
        let reuse = w.doc.subgraphs.get(id).is_some_and(|have| have == sg);
        let new =
            if reuse { id.clone() } else { SubgraphId(pick("sg_", id.as_str(), &mut taken_sg, is_prefixed_id(id.as_str(), "sg_")).into()) };
        sg_map.insert(id.clone(), new);
    }
    let retype = |ty: &NodeTypeRef| match ty {
        NodeTypeRef::Subgraph(s) => NodeTypeRef::Subgraph(sg_map.get(s).cloned().unwrap_or_else(|| s.clone())),
        other => other.clone(),
    };

    // Nodes.
    let mut taken: BTreeSet<String> = w.doc.scope_nodes(scope).into_iter().flat_map(|n| n.keys().map(ToString::to_string)).collect();
    let node_map: BTreeMap<NodeId, NodeId> = fragment
        .nodes
        .keys()
        .map(|old| (old.clone(), NodeId(pick("n_", old.as_str(), &mut taken, NodeId::is_valid(old.as_str())).into())))
        .collect();
    let scope_inputs: Vec<PortName> = match scope {
        Scope::Subgraph(s) => w.doc.subgraphs.get(s).map(|sg| sg.inputs.iter().map(|p| p.name.clone()).collect()).unwrap_or_default(),
        Scope::Root => Vec::new(),
    };
    let mut nodes = NodeMap::new();
    for (old, node) in fragment.nodes.iter() {
        let mut node = node.clone();
        node.ty = retype(&node.ty);
        node.inputs = std::mem::take(&mut node.inputs)
            .into_iter()
            .filter_map(|(port, input)| match input {
                Input::Link { from } if from.node.is_subgraph_inputs() => {
                    scope_inputs.contains(&from.port).then_some((port, Input::Link { from }))
                }
                Input::Link { from } => {
                    Some((port, Input::Link { from: OutPortRef { node: node_map.get(&from.node)?.clone(), port: from.port } }))
                }
                c => Some((port, c)),
            })
            .collect();
        nodes.insert(node_map[old].clone(), node);
    }

    // Layout: reroutes and frames are renamed like nodes; routes follow both.
    let mut taken_l: BTreeSet<String> = w
        .doc
        .scope_layout(scope)
        .map(|l| l.reroutes.keys().map(ToString::to_string).chain(l.frames.keys().map(ToString::to_string)).collect())
        .unwrap_or_default();
    let reroute_map: BTreeMap<RerouteId, RerouteId> = fragment
        .layout
        .reroutes
        .keys()
        .map(|old| (old.clone(), RerouteId(pick("r_", old.as_str(), &mut taken_l, is_prefixed_id(old.as_str(), "r_")).into())))
        .collect();
    let frame_map: BTreeMap<FrameId, FrameId> = fragment
        .layout
        .frames
        .keys()
        .map(|old| (old.clone(), FrameId(pick("f_", old.as_str(), &mut taken_l, is_prefixed_id(old.as_str(), "f_")).into())))
        .collect();
    let delta = at.and_then(|at| top_left(fragment).map(|o| [at[0] - o[0], at[1] - o[1]])).unwrap_or([0.0, 0.0]);
    let mut layout = ScopeLayout::default();
    for (old, l) in &fragment.layout.nodes {
        if let Some(new) = node_map.get(old) {
            let mut l = l.clone();
            l.pos = [l.pos[0] + delta[0], l.pos[1] + delta[1]];
            layout.nodes.insert(new.clone(), l);
        }
    }
    for (old, p) in &fragment.layout.reroutes {
        layout.reroutes.insert(reroute_map[old].clone(), [p[0] + delta[0], p[1] + delta[1]]);
    }
    for (old, f) in &fragment.layout.frames {
        let mut f = f.clone();
        f.rect = [f.rect[0] + delta[0], f.rect[1] + delta[1], f.rect[2], f.rect[3]];
        layout.frames.insert(frame_map[old].clone(), f);
    }
    for (key, via) in &fragment.layout.routes {
        let Some(to) =
            key.parse::<InPortRef>().ok().and_then(|to| Some(InPortRef { node: node_map.get(&to.node)?.clone(), port: to.port }))
        else {
            continue;
        };
        if matches!(nodes.get(&to.node).and_then(|n| n.inputs.get(&to.port)), Some(Input::Link { .. })) {
            layout.routes.insert(to.to_string(), via.iter().filter_map(|r| reroute_map.get(r).cloned()).collect());
        }
    }

    // The resolved fragment is what redo replays: final ids, final coordinates.
    let new_sgs: Vec<SubgraphId> = sg_map.values().filter(|id| !w.doc.subgraphs.contains_key(*id)).cloned().collect();
    let mut scopes = vec![scope.clone()];
    scopes.extend(new_sgs.iter().cloned().map(Scope::Subgraph));
    let undo = w.snapshot(&scopes, false);
    let subgraphs: BTreeMap<SubgraphId, Subgraph> = fragment
        .subgraphs
        .iter()
        .map(|(old, sg)| {
            let mut sg = sg.clone();
            for_each_node_mut(&mut sg.nodes, |_, n| n.ty = retype(&n.ty));
            (sg_map[old].clone(), sg)
        })
        .collect();
    let subgraph_layouts: BTreeMap<SubgraphId, ScopeLayout> =
        fragment.subgraph_layouts.iter().filter_map(|(old, l)| Some((sg_map.get(old)?.clone(), l.clone()))).collect();
    for new in &new_sgs {
        if let Some(sg) = subgraphs.get(new) {
            w.doc.subgraphs.insert(new.clone(), sg.clone());
            if let Some(l) = subgraph_layouts.get(new) {
                w.doc.layout.0.insert(new.to_string(), l.clone());
            }
        }
    }
    if let Some(dst) = w.doc.scope_nodes_mut(scope) {
        nodes.iter().for_each(|(k, v)| {
            dst.insert(k.clone(), v.clone());
        });
    }
    let target = w.doc.scope_layout_mut(scope);
    target.nodes.extend(layout.nodes.clone());
    target.reroutes.extend(layout.reroutes.clone());
    target.frames.extend(layout.frames.clone());
    target.routes.extend(layout.routes.clone());
    if crate::topology::call_cycle(&w.doc).is_some() {
        return Err(EditError::Cycle { path: nodes.keys().cloned().collect() });
    }

    for (old, new) in &node_map {
        w.id_map.insert(old.to_string(), new.to_string());
    }
    for (old, new) in &sg_map {
        w.id_map.insert(old.to_string(), new.to_string());
    }
    for (old, new) in &reroute_map {
        w.id_map.insert(old.to_string(), new.to_string());
    }
    for (old, new) in &frame_map {
        w.id_map.insert(old.to_string(), new.to_string());
    }
    *fragment = Fragment { format: fragment.format.clone(), nodes, layout, subgraphs, subgraph_layouts };
    Ok(vec![undo])
}

//! Paste a fragment: ids that collide are remapped, outside links dropped, coordinates moved.

use super::remap::{Remap, pick};
use super::*;
use std::collections::BTreeSet;

fn names<K: ToString>(m: &BTreeMap<K, K>) -> impl Iterator<Item = (String, String)> + '_ {
    m.iter().map(|(o, n)| (o.to_string(), n.to_string()))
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

pub(super) fn paste(
    w: &mut Work,
    scope: &Scope,
    fragment: &mut Fragment,
    at: Option<[f32; 2]>,
) -> Result<Inverse, EditError> {
    w.scope_ok(scope)?;
    if fragment.format != crate::FRAGMENT_FORMAT {
        return Err(w.bad(format!(
            "not a Graft fragment (format {:?})",
            fragment.format
        )));
    }
    let mut assets = std::mem::take(&mut fragment.assets);
    let mut scopes: Vec<&mut crate::NodeMap> = vec![&mut fragment.nodes];
    scopes.extend(fragment.subgraphs.values_mut().map(|s| &mut s.nodes));
    crate::assets::fit_names(&mut assets, &w.doc.assets, &mut scopes);
    // What reads like a name that comes in now was text in this document, and stays it.
    let mut undo = Vec::new();
    if !assets.is_empty() {
        let before = w.snapshot(&w.doc.scopes().collect::<Vec<_>>(), false);
        if crate::assets::keep_as_text(&mut w.doc, &assets) {
            undo.push(before);
        }
    }
    undo.extend(
        assets
            .keys()
            .map(|n| EditOp::UnbindAsset { name: n.clone() }),
    );
    w.doc.assets.extend(assets.clone());
    // Subgraphs: same id and same content is reused, a clash gets a new id.
    let mut sg_map: BTreeMap<SubgraphId, SubgraphId> = BTreeMap::new();
    let mut taken_sg: BTreeSet<String> = w.doc.subgraphs.keys().map(ToString::to_string).collect();
    for (id, sg) in &fragment.subgraphs {
        let reuse = w.doc.subgraphs.get(id).is_some_and(|have| have == sg);
        let new = if reuse {
            id.clone()
        } else {
            SubgraphId(
                pick(
                    "sg_",
                    id.as_str(),
                    &mut taken_sg,
                    is_prefixed_id(id.as_str(), "sg_"),
                )
                .into(),
            )
        };
        sg_map.insert(id.clone(), new);
    }
    let retype = |ty: &NodeTypeRef| match ty {
        NodeTypeRef::Subgraph(s) => {
            NodeTypeRef::Subgraph(sg_map.get(s).cloned().unwrap_or_else(|| s.clone()))
        }
        other => other.clone(),
    };

    // Nodes, reroutes and frames that collide are renamed; links and routes follow.
    let mut taken: BTreeSet<String> = w
        .doc
        .scope_nodes(scope)
        .into_iter()
        .flat_map(|n| n.keys().map(ToString::to_string))
        .collect();
    let mut taken_l: BTreeSet<String> = w
        .doc
        .scope_layout(scope)
        .map(|l| {
            l.reroutes
                .keys()
                .map(ToString::to_string)
                .chain(l.frames.keys().map(ToString::to_string))
                .collect()
        })
        .unwrap_or_default();
    let remap = Remap {
        nodes: fragment
            .nodes
            .keys()
            .map(|old| {
                (
                    old.clone(),
                    NodeId(
                        pick(
                            "n_",
                            old.as_str(),
                            &mut taken,
                            NodeId::is_valid(old.as_str()),
                        )
                        .into(),
                    ),
                )
            })
            .collect(),
        reroutes: fragment
            .layout
            .reroutes
            .keys()
            .map(|old| {
                (
                    old.clone(),
                    RerouteId(
                        pick(
                            "r_",
                            old.as_str(),
                            &mut taken_l,
                            is_prefixed_id(old.as_str(), "r_"),
                        )
                        .into(),
                    ),
                )
            })
            .collect(),
        frames: fragment
            .layout
            .frames
            .keys()
            .map(|old| {
                (
                    old.clone(),
                    FrameId(
                        pick(
                            "f_",
                            old.as_str(),
                            &mut taken_l,
                            is_prefixed_id(old.as_str(), "f_"),
                        )
                        .into(),
                    ),
                )
            })
            .collect(),
        delta: at
            .and_then(|at| top_left(fragment).map(|o| [at[0] - o[0], at[1] - o[1]]))
            .unwrap_or([0.0, 0.0]),
    };
    let scope_inputs: Vec<PortName> = match scope {
        Scope::Subgraph(s) => w
            .doc
            .subgraphs
            .get(s)
            .map(|sg| sg.inputs.iter().map(|p| p.name.clone()).collect())
            .unwrap_or_default(),
        Scope::Root => Vec::new(),
    };
    let mut nodes = remap.nodes(fragment.nodes.iter(), |from| {
        (from.node.is_subgraph_inputs() && scope_inputs.contains(&from.port))
            .then(|| Input::Link { from: from.clone() })
    });
    for_each_node_mut(&mut nodes, |_, n| n.ty = retype(&n.ty));
    let layout = remap.layout(&fragment.layout, &nodes);

    // The resolved fragment is what redo replays: final ids, final coordinates.
    let new_sgs: Vec<SubgraphId> = sg_map
        .values()
        .filter(|id| !w.doc.subgraphs.contains_key(*id))
        .cloned()
        .collect();
    let mut scopes = vec![scope.clone()];
    scopes.extend(new_sgs.iter().cloned().map(Scope::Subgraph));
    undo.insert(0, w.snapshot(&scopes, false));
    let subgraphs: BTreeMap<SubgraphId, Subgraph> = fragment
        .subgraphs
        .iter()
        .map(|(old, sg)| {
            let mut sg = sg.clone();
            for_each_node_mut(&mut sg.nodes, |_, n| n.ty = retype(&n.ty));
            (sg_map[old].clone(), sg)
        })
        .collect();
    let subgraph_layouts: BTreeMap<SubgraphId, ScopeLayout> = fragment
        .subgraph_layouts
        .iter()
        .filter_map(|(old, l)| Some((sg_map.get(old)?.clone(), l.clone())))
        .collect();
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
        return Err(EditError::Cycle {
            path: nodes.keys().cloned().collect(),
        });
    }

    w.id_map.extend(
        names(&remap.nodes)
            .chain(names(&sg_map))
            .chain(names(&remap.reroutes))
            .chain(names(&remap.frames)),
    );
    *fragment = Fragment {
        format: fragment.format.clone(),
        nodes,
        layout,
        subgraphs,
        subgraph_layouts,
        assets,
    };
    Ok(undo)
}

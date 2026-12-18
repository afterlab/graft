//! Step 8: exact output sizes. A node asked for a size its family cannot sample (1920x1080 on FLUX.1,
//! whose sides are multiples of 16) samples the next valid size, and the decoder that reads its latent
//! crops the picture back (`crop_to`). It does not matter how the size was asked for: a preset, width and
//! height on the node, either of them as an interface input or `--set`, or wired constants, since all of
//! them are constants of the flat graph by now. Nothing changes when the family samples the size, when the
//! decoder has a `crop_to` of its own, or when no decoder can crop (the node then rounds or refuses, as it
//! does by itself). The document in the run's record keeps the size that was asked for.

use crate::Ctx;
use crate::check::Typed;
use crate::flat::{Asked, DocRef, FIn, FNode, Flat, Idx};
use graft_graph::size::{CROP_PORT, asked_size, size_preset, spec_of};
use graft_graph::{FlowKind, GraphDoc, Subgraph, flow_body};
use graft_types::*;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn exact(cx: &Ctx<'_>, flat: &mut Flat, t: &mut Typed) {
    t.asked = vec![None; flat.nodes.len()];
    let crop = PortName::new(CROP_PORT);
    let mut steps: BTreeMap<Idx, u32> = BTreeMap::new();
    let mut crops: Vec<(Idx, Asked)> = Vec::new();
    let mut read: BTreeSet<Idx> = BTreeSet::new();
    for &i in &t.order {
        let node = &flat.nodes[i];
        if !node.alive {
            continue;
        }
        if node.spec.input_port(&crop).is_some() {
            let own = match node.inputs.get(&crop) {
                None => false,
                Some(FIn::Const(v)) => v.as_str().is_some_and(|s| !s.trim().is_empty()),
                Some(_) => true,
            };
            if let Some(a) = reads(flat, t, node).filter(|_| !own) {
                read.extend(a.by);
                crops.push((i, a));
            }
        } else if node.flow.is_some() {
            if let Some(a) = reads(flat, t, node).filter(|_| bodies_crop(cx, node)) {
                read.extend(a.by);
            }
        } else if let Some(arch) = t.outs[i].values().find_map(latent_arch) {
            let constant = |p: &PortSpec| flat.constant(i, &p.name);
            t.asked[i] = match asked_size(&node.spec, constant) {
                Some((width, height)) => {
                    // A first pass this one replaces: no decoder crops it, so it only has to be valid.
                    read.extend(reads(flat, t, node).and_then(|a| a.by));
                    let step = step(cx, node, arch);
                    steps.insert(i, step);
                    let off = width % step != 0 || height % step != 0;
                    off.then_some(Asked {
                        width,
                        height,
                        by: Some(i),
                    })
                }
                None => reads(flat, t, node),
            };
        }
    }
    for (i, a) in crops {
        let size = json!(format!("{}x{}", a.width, a.height));
        flat.nodes[i].inputs.insert(crop.clone(), FIn::Const(size));
    }
    for i in read {
        let (Some(a), Some(step)) = (t.asked[i], steps.get(&i)) else {
            continue;
        };
        let spec = flat.nodes[i].spec.clone();
        let inputs = &mut flat.nodes[i].inputs;
        if let Some(p) = size_preset(&spec) {
            inputs.insert(p.name.clone(), FIn::Const(json!("custom")));
        }
        for (name, side) in [("width", a.width), ("height", a.height)] {
            let side = side.next_multiple_of(*step);
            inputs.insert(PortName::new(name), FIn::Const(json!(side)));
        }
    }
}

/// The exact size behind the first latent a node reads (the picture's: a joint latent's sound comes after it).
fn reads(flat: &Flat, t: &Typed, node: &FNode) -> Option<Asked> {
    let ports = node.spec.inputs.iter().map(|p| p.name.as_str());
    ports
        .flat_map(|base| node.inputs.iter().filter(move |(p, _)| p.base() == base))
        .map(|(_, v)| v)
        .find(|v| {
            t.src_type(flat, v)
                .is_some_and(|ty| latent_arch(&ty).is_some())
        })
        .and_then(|v| t.asked_in(flat, v))
}

fn latent_arch(ty: &Type) -> Option<ArchId> {
    match ty {
        Type::Latent(a) => Some(a.clone()),
        Type::List(e) => latent_arch(e),
        _ => None,
    }
}

/// What the sides of a node's size must be a multiple of: its family's step, or its own where that is
/// coarser (SCAIL-2 takes 32 on Wan 2.1's 16).
fn step(cx: &Ctx<'_>, node: &FNode, arch: ArchId) -> u32 {
    let family = cx.specs.latent(&arch).map_or(1, |l| l.step());
    let own = node
        .spec
        .input_port(&PortName::new("width"))
        .and_then(|p| p.constraints.step)
        .map_or(1, |s| s as u32);
    family.max(own).max(1)
}

/// Whether a flow node's body has a decoder that crops (the body compiles later, with the size in its
/// parameter's facts).
fn bodies_crop(cx: &Ctx<'_>, node: &FNode) -> bool {
    let (Some(info), Some(kind)) = (&node.flow, FlowKind::of(&node.spec)) else {
        return false;
    };
    let doc = match &info.doc {
        DocRef::User => cx.doc.clone(),
        DocRef::Plugin(d) => d.clone(),
    };
    kind.body_props().iter().any(|prop| {
        flow_body(&node.props, prop, &doc.subgraphs)
            .is_ok_and(|(_, body)| crop_inside(cx, &doc, body, 0))
    })
}

fn crop_inside(cx: &Ctx<'_>, doc: &GraphDoc, sg: &Subgraph, depth: usize) -> bool {
    let crop = PortName::new(CROP_PORT);
    sg.nodes.values().any(|n| match &n.ty {
        NodeTypeRef::Subgraph(id) => {
            let inner = doc.subgraphs.get(id).filter(|_| depth < 8);
            inner.is_some_and(|sg| crop_inside(cx, doc, sg, depth + 1))
        }
        ty => spec_of(cx.specs, ty).is_some_and(|s| s.input_port(&crop).is_some()),
    })
}

//! Step 3: node modes. Muted nodes leave the graph together with everything only they feed; a
//! bypassed node's outputs are fed from its first input of an assignable type (resolved during the
//! type check, which knows the types).

use crate::check::Typed;
use crate::diags::Diags;
use crate::flat::{FIn, Flat, Idx};
use graft_graph::NodeMode;
use graft_types::*;

/// Removes muted nodes, then (until nothing changes) every node fed only by removed nodes or that
/// would lose a required input to them; other consumers lose the link (an optional input is simply
/// left out, as a `Sampler` whose muted negative encode drops its `negative`).
pub(crate) fn drop_muted(flat: &mut Flat) {
    for n in flat.nodes.iter_mut().filter(|n| n.mode == NodeMode::Muted) {
        n.alive = false;
    }
    loop {
        let mut changed = false;
        for i in 0..flat.nodes.len() {
            if flat.nodes[i].alive && loses_too_much(flat, i) {
                flat.nodes[i].alive = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for i in 0..flat.nodes.len() {
        if flat.nodes[i].alive {
            flat.settle(i);
        }
    }
}

fn loses_too_much(flat: &Flat, i: Idx) -> bool {
    let n = &flat.nodes[i];
    let dead = |v: &FIn| matches!(v, FIn::Link(j, _) if !flat.nodes[*j].alive);
    let links: Vec<&FIn> = n
        .inputs
        .values()
        .filter(|v| matches!(v, FIn::Link(..)))
        .collect();
    if !links.is_empty() && links.iter().all(|v| dead(v)) {
        return true;
    }
    n.spec
        .inputs
        .iter()
        .filter(|p| !p.optional && p.default.is_none())
        .any(|p| {
            let instances: Vec<&FIn> = n
                .inputs
                .iter()
                .filter(|(k, _)| k.base() == p.name.as_str())
                .map(|(_, v)| v)
                .collect();
            let lost = instances.iter().any(|v| dead(v));
            let left = instances.iter().filter(|v| !dead(v)).count() as u32;
            lost && left < p.variadic.map_or(1, |v| v.min)
        })
}

/// Aliases each output of the bypassed node `i` to its first input (in spec order) whose type fits
/// without mapping. An output that is read but has no such input is an error.
pub(crate) fn bypass(
    diags: &mut Diags,
    flat: &mut Flat,
    t: &Typed,
    i: Idx,
    outputs: &[(PortName, Option<Type>)],
    read: &[PortName],
) {
    let node = &flat.nodes[i];
    let mut ordered: Vec<(&PortName, &FIn)> = node.inputs.iter().collect();
    let rank = |p: &PortName| {
        node.spec
            .inputs
            .iter()
            .position(|s| s.name.as_str() == p.base())
            .unwrap_or(usize::MAX)
    };
    ordered.sort_by_key(|(p, _)| (rank(p), p.variadic_index()));
    let mut found = Vec::new();
    for (out, ty) in outputs {
        let pick = ty.as_ref().and_then(|ty| {
            ordered.iter().find(|(_, v)| {
                t.src_type(flat, v).is_some_and(|src| {
                    let fits = assignable(
                        &src,
                        &TypeExpr::Concrete(ty.clone()),
                        &mut Bindings::default(),
                    );
                    matches!(fits, Ok(c) if c != Coercion::ImplicitMap)
                })
            })
        });
        match pick {
            Some((_, v)) => found.push((out.clone(), (*v).clone())),
            None if read.contains(out) => {
                let what = ty
                    .as_ref()
                    .map_or_else(|| "an unresolved type".to_owned(), |t| t.to_string());
                diags.error(
                    "type.mismatch",
                    format!(
                        "{} is bypassed but has no input that can feed its output {out} ({what})",
                        node.spec.title
                    ),
                    &node.origin,
                    &node.path,
                    None,
                );
            }
            None => {}
        }
    }
    for (out, v) in found {
        flat.alias.insert((i, out), v);
    }
    flat.nodes[i].alive = false;
}

//! Step 5: implicit maps. A node with an `ImplicitMap` link (`List<T>` into `T`) becomes a one-node
//! `Map` region; a mapped node whose element-wise inputs come from one existing region joins it, so a
//! chain runs per element (`MaskGrow → CropToMask → VAEEncode → … → VAEDecode` in the face detailer).

use crate::check::Typed;
use crate::flat::{FIn, Flat, Idx};
use graft_types::*;
use std::collections::BTreeSet;

#[derive(Default)]
pub(crate) struct Groups {
    /// The group of each flat node.
    pub of: Vec<Option<usize>>,
    /// Members of each group, in topological order.
    pub members: Vec<Vec<Idx>>,
}

pub(crate) fn group(flat: &Flat, t: &Typed) -> Groups {
    let mut g = Groups {
        of: vec![None; flat.nodes.len()],
        members: Vec::new(),
    };
    for &i in t.order.iter().filter(|&&i| flat.nodes[i].alive) {
        let Some(typing) = t.typing[i].as_ref().filter(|ty| ty.mapped) else {
            continue;
        };
        let is_map = |p: &PortName| matches!(typing.links.get(p), Some(Ok(Coercion::ImplicitMap)));
        let node = &flat.nodes[i];
        let feeding: BTreeSet<usize> = node
            .inputs
            .iter()
            .filter(|(p, _)| is_map(p))
            .filter_map(|(_, v)| {
                if let FIn::Link(j, _) = v {
                    g.of[*j]
                } else {
                    None
                }
            })
            .collect();
        let join = match feeding.first() {
            Some(&k) if feeding.len() == 1 => {
                // Every link from the group must be element-wise, and no outside input may depend on the
                // group (that would make the region feed itself).
                let element_only = node.inputs.iter().all(|(p, v)| {
                    !matches!(v, FIn::Link(j, _) if g.of[*j] == Some(k)) || is_map(p)
                });
                let convex = node.inputs.values().all(|v| match v {
                    FIn::Link(j, _) if g.of[*j] != Some(k) => !depends_on(flat, *j, k, &g.of),
                    _ => true,
                });
                (element_only && convex).then_some(k)
            }
            _ => None,
        };
        let k = join.unwrap_or_else(|| {
            g.members.push(Vec::new());
            g.members.len() - 1
        });
        g.of[i] = Some(k);
        g.members[k].push(i);
    }
    g
}

/// Whether `start` reads (transitively) from a member of group `k`.
fn depends_on(flat: &Flat, start: Idx, k: usize, of: &[Option<usize>]) -> bool {
    let mut seen = BTreeSet::new();
    let mut stack = vec![start];
    while let Some(n) = stack.pop() {
        if of[n] == Some(k) {
            return true;
        }
        if seen.insert(n) {
            stack.extend(flat.sources(n));
        }
    }
    false
}

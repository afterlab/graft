//! The id remap that collapse, expand and paste share: nodes copied under new ids with their links
//! rewritten, and a layout carried over to the new ids.

use super::*;
use std::collections::BTreeSet;

/// `wanted` when it is valid and free, else a fresh generated id; either way it is now taken.
pub(super) fn pick(
    prefix: &str,
    wanted: &str,
    taken: &mut BTreeSet<String>,
    valid: bool,
) -> String {
    let id = if valid && !taken.contains(wanted) {
        wanted.to_owned()
    } else {
        fresh_id(prefix, random_u32, |s| taken.contains(s))
    };
    taken.insert(id.clone());
    id
}

/// New ids for copied nodes, reroutes and frames, and how far the copy moves.
#[derive(Default)]
pub(super) struct Remap {
    pub nodes: BTreeMap<NodeId, NodeId>,
    pub reroutes: BTreeMap<RerouteId, RerouteId>,
    pub frames: BTreeMap<FrameId, FrameId>,
    pub delta: [f32; 2],
}

impl Remap {
    /// Each mapped node of `src` under its new id. A link from a mapped node follows the map; any other
    /// link (`$in` or a node that is not copied) becomes what `outside` returns, or the input is dropped (a part of a
    /// list stays, empty).
    pub fn nodes<'a>(
        &self,
        src: impl IntoIterator<Item = (&'a NodeId, &'a Node)>,
        outside: impl Fn(&OutPortRef) -> Option<Input>,
    ) -> NodeMap {
        src.into_iter()
            .filter_map(|(old, node)| {
                let mut node = node.clone();
                node.inputs = std::mem::take(&mut node.inputs)
                    .into_iter()
                    .filter_map(|(port, input)| match input {
                        Input::Link { from } => match self.nodes.get(&from.node) {
                            Some(n) => Some((
                                port,
                                Input::Link {
                                    from: OutPortRef {
                                        node: n.clone(),
                                        port: from.port,
                                    },
                                },
                            )),
                            None => {
                                let left = || crate::parts::left_behind(&port);
                                outside(&from).or_else(left).map(|i| (port, i))
                            }
                        },
                        c => Some((port, c)),
                    })
                    .collect();
                Some((self.nodes.get(old)?.clone(), node))
            })
            .collect()
    }

    /// `src` under the new ids, moved by `delta`. A route stays only where `nodes` still has a link.
    pub fn layout(&self, src: &ScopeLayout, nodes: &NodeMap) -> ScopeLayout {
        let at = |p: [f32; 2]| [p[0] + self.delta[0], p[1] + self.delta[1]];
        let mut out = ScopeLayout::default();
        for (old, l) in &src.nodes {
            if let Some(new) = self.nodes.get(old) {
                out.nodes.insert(
                    new.clone(),
                    NodeLayout {
                        pos: at(l.pos),
                        ..l.clone()
                    },
                );
            }
        }
        for (old, p) in &src.reroutes {
            if let Some(new) = self.reroutes.get(old) {
                out.reroutes.insert(new.clone(), at(*p));
            }
        }
        for (old, f) in &src.frames {
            if let Some(new) = self.frames.get(old) {
                let [x, y] = at([f.rect[0], f.rect[1]]);
                out.frames.insert(
                    new.clone(),
                    Frame {
                        rect: [x, y, f.rect[2], f.rect[3]],
                        ..f.clone()
                    },
                );
            }
        }
        for (key, via) in &src.routes {
            let Some(to) = key.parse::<InPortRef>().ok().and_then(|to| {
                Some(InPortRef {
                    node: self.nodes.get(&to.node)?.clone(),
                    port: to.port,
                })
            }) else {
                continue;
            };
            let via: Vec<RerouteId> = via
                .iter()
                .filter_map(|r| self.reroutes.get(r).cloned())
                .collect();
            if !via.is_empty()
                && matches!(
                    nodes.get(&to.node).and_then(|n| n.inputs.get(&to.port)),
                    Some(Input::Link { .. })
                )
            {
                out.routes.insert(to.to_string(), via);
            }
        }
        out
    }
}

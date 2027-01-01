//! Frame membership and frame modes. A node belongs to every frame whose rectangle holds its
//! position (the top-left corner of its card, so the document alone decides it: node heights are
//! not stored); frames are ordered innermost first (smallest area, then id). The innermost frame
//! that is not active decides the node's mode, overriding the node's own; computed, never stored.

use crate::doc::{Frame, FrameMode, GraphDoc, NodeMode, Scope, ScopeLayout};
use graft_types::{FrameId, NodeId};
use std::collections::BTreeMap;

impl Frame {
    /// Whether the point (graph units) lies inside the frame's rectangle, edges included.
    pub fn holds(&self, p: [f32; 2]) -> bool {
        let [x, y, w, h] = self.rect;
        p[0] >= x && p[0] <= x + w && p[1] >= y && p[1] <= y + h
    }

    pub(crate) fn area(&self) -> f32 {
        self.rect[2].max(0.0) * self.rect[3].max(0.0)
    }
}

impl ScopeLayout {
    /// The frames holding node `id`, innermost first (empty for a node without a layout entry).
    pub fn frames_of(&self, id: &NodeId) -> Vec<(&FrameId, &Frame)> {
        let Some(pos) = self.nodes.get(id).map(|n| n.pos) else {
            return Vec::new();
        };
        let mut held: Vec<(&FrameId, &Frame)> =
            self.frames.iter().filter(|(_, f)| f.holds(pos)).collect();
        held.sort_by(|a, b| a.1.area().total_cmp(&b.1.area()).then_with(|| a.0.cmp(b.0)));
        held
    }

    /// The innermost frame holding each node that some frame holds.
    pub fn frame_members(&self) -> BTreeMap<NodeId, FrameId> {
        self.nodes
            .keys()
            .filter_map(|id| Some((id.clone(), self.frames_of(id).first()?.0.clone())))
            .collect()
    }

    /// The frame that sets node `id`'s mode and that mode: the innermost frame holding it that is
    /// not active.
    pub fn frame_mode_of(&self, id: &NodeId) -> Option<(FrameId, FrameMode)> {
        self.frames_of(id)
            .into_iter()
            .find(|(_, f)| !f.mode.is_active())
            .map(|(fid, f)| (fid.clone(), f.mode))
    }

    /// The node modes the scope's frames impose, for the nodes a non-active frame holds.
    pub fn frame_modes(&self) -> BTreeMap<NodeId, NodeMode> {
        if self.frames.values().all(|f| f.mode.is_active()) {
            return BTreeMap::new();
        }
        self.nodes
            .keys()
            .filter_map(|id| {
                let (_, mode) = self.frame_mode_of(id)?;
                Some((id.clone(), mode.node_mode()?))
            })
            .collect()
    }
}

impl GraphDoc {
    /// The node modes the frames of `scope` impose ([`ScopeLayout::frame_modes`]).
    pub fn frame_modes(&self, scope: &Scope) -> BTreeMap<NodeId, NodeMode> {
        self.scope_layout(scope)
            .map(ScopeLayout::frame_modes)
            .unwrap_or_default()
    }

    /// The mode a node runs with: its frame's when a non-active frame holds it, else its own.
    pub fn effective_mode(&self, scope: &Scope, id: &NodeId) -> Option<NodeMode> {
        let own = self.node(scope, id)?.mode;
        let framed = self
            .scope_layout(scope)
            .and_then(|l| l.frame_mode_of(id))
            .and_then(|(_, m)| m.node_mode());
        Some(framed.unwrap_or(own))
    }
}

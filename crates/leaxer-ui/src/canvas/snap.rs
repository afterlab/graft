//! Snap to grid: node, reroute and frame moves, frame resizes, pasted and added nodes and the
//! keyboard nudge land on the dotted grid (`Size::NodeGrid`) while snapping is on. Alt held during
//! a drag bypasses it. A multi-selection snaps its anchor (the first node, else reroute, else
//! frame) and keeps every relative offset. Node sizes are multiples of the grid too
//! (`round_up`), so snapped edges line up.

use gpui_kit::*;
use leaxer_graph::{EditOp, Transaction};
use leaxer_tokens::{self as tk, Size};

use super::view::CanvasView;
use leaxer_types::{NodeId, RerouteId};

/// The grid spacing (graph units).
pub fn cell() -> f32 {
    tk::size(Size::NodeGrid)
}

/// The nearest grid line.
pub fn snap(v: f32) -> f32 {
    (v / cell()).round() * cell()
}

/// The next grid line at or above `v` (sizes).
pub fn round_up(v: f32) -> f32 {
    (v / cell() - 1e-4).ceil() * cell()
}

/// The move `d` of something at `origin`, adjusted so it ends on the grid.
pub fn snapped_delta(origin: Point<f32>, d: Point<f32>) -> Point<f32> {
    point(snap(origin.x + d.x) - origin.x, snap(origin.y + d.y) - origin.y)
}

impl CanvasView {
    /// Whether moves snap right now: the setting, unless Alt is held.
    pub(super) fn snapping(&self) -> bool {
        self.settings.snap_to_grid && !self.snap_bypass
    }

    /// A position for something placed (pasted, added): on the grid while snapping is on.
    pub(super) fn placed(&self, at: [f32; 2]) -> [f32; 2] {
        if self.settings.snap_to_grid { [snap(at[0]), snap(at[1])] } else { at }
    }

    pub(super) fn toggle_snap(&mut self, cx: &mut Context<Self>) {
        self.settings.snap_to_grid = !self.settings.snap_to_grid;
        self.log(format_args!("snap to grid {}", if self.settings.snap_to_grid { "on" } else { "off" }));
        self.save_settings();
        cx.notify();
    }

    pub(super) fn toggle_grid(&mut self, cx: &mut Context<Self>) {
        self.settings.show_grid = !self.settings.show_grid;
        self.save_settings();
        cx.notify();
    }

    /// Arrow keys: the selected nodes and reroutes move one grid cell (`steps` cells with Shift), one
    /// transaction. Locked nodes stay put.
    pub(super) fn nudge(&mut self, dx: f32, dy: f32, cx: &mut Context<Self>) {
        let d = [dx * cell(), dy * cell()];
        let graph = self.shared.graph.borrow();
        let moved: Vec<u32> = self.sel.nodes.iter().copied().filter(|i| !graph.nodes[*i as usize].locked).collect();
        let ids: Vec<NodeId> = moved.iter().map(|i| NodeId::new(graph.nodes[*i as usize].id.as_ref())).collect();
        let reroutes: Vec<RerouteId> = self.sel.reroutes.iter().map(|i| RerouteId::new(graph.reroutes[*i as usize].id.as_ref())).collect();
        let scope = self.editor.scope().clone();
        let settle = super::clearance::settle(&graph, moved, &scope);
        drop(graph);
        if ids.is_empty() && reroutes.is_empty() {
            return;
        }
        let mut ops = Vec::new();
        let label = if ids.len() == 1 && reroutes.is_empty() { format!("Nudge {}", self.named(&ids)) } else { "Nudge selection".to_owned() };
        if !ids.is_empty() {
            ops.push(EditOp::MoveNodes { scope: scope.clone(), ids, delta: d });
            ops.extend(settle);
        }
        if !reroutes.is_empty() {
            ops.push(EditOp::MoveReroutes { scope, ids: reroutes, delta: d });
        }
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }
}

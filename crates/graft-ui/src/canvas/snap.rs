//! Snap to grid: node, reroute and frame moves, pasted and added nodes and the keyboard nudge land on the
//! dotted grid (`Size::NodeGrid`) while snapping is on (the default). Alt held during a drag bypasses it.
//! Frames are structure: a new, fitted, grown or resized frame lands on the grid whether snapping is on
//! or off. A multi-selection snaps its anchor (the first frame, else node, else
//! reroute) and keeps every relative offset. Node sizes are multiples of the grid too (`round_up`), a
//! frame's padding is one cell and a fitted frame rounds outward, so frames, card edges and the dots
//! share one lattice. Graph > Align to Grid (`align.rs`) puts what is off it back on it.

use gpui_kit::*;
use graft_graph::{EditOp, Transaction};
use graft_tokens::{self as tk, Size};

use super::view::CanvasView;
use graft_types::{NodeId, RerouteId};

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

/// The grid line at or below `v`.
pub fn round_down(v: f32) -> f32 {
    (v / cell() + 1e-4).floor() * cell()
}

/// The smallest rectangle on the grid that holds `r` (x, y, width, height).
pub fn outward(r: [f32; 4]) -> [f32; 4] {
    let (x, y) = (round_down(r[0]), round_down(r[1]));
    [x, y, round_up(r[0] + r[2]) - x, round_up(r[1] + r[3]) - y]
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

    /// A frame's rectangle around content `b` (graph units): one grid cell of padding, the title band above,
    /// and outward to the grid, Snap on or off (frames are structure), so frames around similar content line up.
    pub(super) fn frame_around(&self, b: Bounds<f32>) -> [f32; 4] {
        let pad = cell();
        let top = super::geometry::title_band() + pad;
        outward([b.origin.x - pad, b.origin.y - top, b.size.width + 2.0 * pad, b.size.height + top + pad])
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
            // Up and down step through the rows of a subgraph's inputs and outputs cards.
            if dy != 0.0 && self.lit_socket().is_some() {
                self.step_socket(dy as isize, cx);
            } else {
                self.pan_step(dx, dy, cx);
            }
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

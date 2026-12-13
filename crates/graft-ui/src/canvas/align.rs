//! Graph > Align to Grid: the selection, or everything in the graph on screen when nothing is selected,
//! moves onto the grid in one undoable step. Node origins go to the nearest grid point and widths (and
//! heights set by hand) to whole cells; reroutes go to the nearest point; a frame rounds outward to the grid
//! and grows by whole cells to keep holding the nodes it held. Locked nodes and frames stay put. Nothing
//! else aligns a document: opening one never moves anything.

use gpui_kit::*;
use graft_graph::{EditOp, Item, Transaction};
use graft_types::{FrameId, NodeId, RerouteId};

use super::geometry;
use super::project::is_fixed;
use super::snap::{cell, outward, round_up, snap};
use super::view::CanvasView;

/// Whether `inner` lies wholly inside `outer` (x, y, width, height).
fn holds(outer: [f32; 4], inner: [f32; 4]) -> bool {
    inner[0] >= outer[0] && inner[1] >= outer[1] && inner[0] + inner[2] <= outer[0] + outer[2] && inner[1] + inner[3] <= outer[1] + outer[3]
}

impl CanvasView {
    pub(super) fn align_to_grid(&mut self, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let Some(layout) = doc.scope_layout(&scope).cloned() else { return };
        let items = &self.editor.selection().items;
        let all = !items.iter().any(|i| matches!(i, Item::Node(s, _) | Item::Reroute(s, _) | Item::Frame(s, _) if *s == scope));
        let graph = self.shared.graph.borrow();
        let picked = |item: Item| all || items.contains(&item);
        // Nodes: where the document saved them (or the canvas placed them) and the size the canvas shows.
        let mut nodes: Vec<(NodeId, [f32; 4], bool)> = Vec::new();
        for n in graph.nodes.iter().filter(|n| !is_fixed(&n.id)) {
            let id = NodeId::new(n.id.as_ref());
            let b = geometry::node_bounds(n);
            let pos = layout.nodes.get(&id).map_or([n.pos.x, n.pos.y - n.shift], |l| l.pos);
            let mine = !n.locked && picked(Item::Node(scope.clone(), id.clone()));
            nodes.push((id, [pos[0], pos[1], b.size.width, b.size.height], mine));
        }
        drop(graph);
        let moved = |r: [f32; 4]| [snap(r[0]), snap(r[1]), round_up(r[2]), round_up(r[3])];
        let mut ops = Vec::new();
        let mut count = 0usize;
        for (id, r, _) in nodes.iter().filter(|n| n.2) {
            let to = moved(*r);
            // A node the canvas placed by itself keeps the width it shows.
            let saved = layout.nodes.get(id).cloned().unwrap_or(graft_graph::NodeLayout { width: Some(r[2]), ..Default::default() });
            let (width, height) = (saved.width.map(round_up), saved.height.map(round_up));
            if layout.nodes.contains_key(id) && saved.pos == [to[0], to[1]] && saved.width == width && saved.height == height {
                continue;
            }
            let mut l = saved;
            (l.pos, l.width, l.height) = ([to[0], to[1]], width, height);
            ops.push(EditOp::SetNodeLayout { scope: scope.clone(), id: id.clone(), layout: Some(l) });
            count += 1;
        }
        // Reroutes: one move per reroute that is off the grid.
        for (id, p) in layout.reroutes.iter().filter(|(id, _)| picked(Item::Reroute(scope.clone(), RerouteId::new(id.as_str())))) {
            let d = [snap(p[0]) - p[0], snap(p[1]) - p[1]];
            if d != [0.0, 0.0] {
                ops.push(EditOp::MoveReroutes { scope: scope.clone(), ids: vec![id.clone()], delta: d });
                count += 1;
            }
        }
        // Frames: outward to the grid, then out by a padding cell past any node they held that now sticks out.
        for (id, f) in layout.frames.iter().filter(|(id, f)| !f.locked && picked(Item::Frame(scope.clone(), FrameId::new(id.as_str())))) {
            let mut rect = outward(f.rect);
            for (_, r, mine) in nodes.iter().filter(|n| holds(f.rect, n.1)) {
                let to = if *mine { moved(*r) } else { *r };
                if !holds(rect, to) {
                    let pad = cell();
                    let (x0, y0) = (rect[0].min(to[0] - pad), rect[1].min(to[1] - pad));
                    let (x1, y1) = ((rect[0] + rect[2]).max(to[0] + to[2] + pad), (rect[1] + rect[3]).max(to[1] + to[3] + pad));
                    rect = outward([x0, y0, x1 - x0, y1 - y0]);
                }
            }
            if rect != f.rect {
                let mut frame = f.clone();
                frame.rect = rect;
                ops.push(EditOp::UpdateFrame { scope: scope.clone(), id: id.clone(), frame });
                count += 1;
            }
        }
        if ops.is_empty() {
            self.notice("Everything is on the grid");
            return;
        }
        let label = format!("Align {} to the grid", super::labels::plural(count, "item"));
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }
}

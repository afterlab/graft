//! Keep clear: a node whose media slot grew (a preview after a run, a loader's file), or whose list of
//! parts did, pushes the nodes under it down, so grown cards never land on the cards below them. Saved positions stay as they
//! are: the push is a display offset (`CanvasNode::shift`) recomputed from the saved layout whenever
//! a slot height changes, and a move or nudge of a pushed node commits where it was shown.
//!
//! The rule, per node in saved top-to-bottom order: every node above it that overlaps it
//! horizontally and was clear of it in the saved layout (its rows ended above this node's top) keeps
//! the saved gap between them, up to `NodeRowGap`, under its grown and pushed bottom. Nodes that
//! overlapped in the saved layout stay as they were. A frame that held a grown or pushed node grows the
//! same way, so the node stays inside it, by whole grid cells (its bottom stays on the grid).

use graft_graph::{EditOp, Scope};
use graft_tokens::{self as tk, Size};
use graft_types::NodeId;

use super::geometry;
use super::model::{CanvasGraph, CanvasNode};

/// A node's saved geometry: left, right, top, and the bottom of its rows without the media slot and the
/// rows of a list past its minimum.
#[derive(Clone, Copy)]
struct Saved {
    left: f32,
    right: f32,
    top: f32,
    rows_bottom: f32,
}

fn saved(node: &CanvasNode) -> Saved {
    let top = node.pos.y - node.shift;
    // A node sized by hand saved its height: only growth past it pushes.
    let bottom = match node.height {
        Some(h) => top + h.min(geometry::node_height(node)),
        None => top + geometry::node_height(node) - node.slots.media.map_or(0.0, |s| s.height) - node.slots.extra,
    };
    Saved { left: node.pos.x, right: node.pos.x + node.width, top, rows_bottom: bottom }
}

/// For a transaction that moves `nodes`: the extra moves that land each pushed one where it was
/// shown (its saved position plus its push), so it does not jump when the push is recomputed.
pub fn settle(graph: &CanvasGraph, nodes: impl IntoIterator<Item = u32>, scope: &Scope) -> Vec<EditOp> {
    nodes
        .into_iter()
        .filter_map(|ix| graph.nodes.get(ix as usize))
        .filter(|n| n.shift > 0.01)
        .map(|n| EditOp::MoveNodes { scope: scope.clone(), ids: vec![NodeId::new(n.id.as_ref())], delta: [0.0, n.shift] })
        .collect()
}

/// A frame's saved rectangle (its bottom without growth).
#[derive(Clone, Copy)]
struct SavedFrame {
    left: f32,
    right: f32,
    top: f32,
    bottom: f32,
}

impl SavedFrame {
    fn holds(&self, b: &Saved) -> bool {
        b.left >= self.left && b.right <= self.right && b.top >= self.top && b.rows_bottom <= self.bottom
    }

    /// The bottom the frame needs: its saved margin under each grown or pushed node it held, up to
    /// `gap`, and never above its saved bottom.
    fn shown_bottom(&self, base: &[Saved], pushers: &[(usize, f32)], gap: f32) -> f32 {
        pushers
            .iter()
            .filter(|(j, _)| self.holds(&base[*j]))
            .map(|(j, shown)| shown + (self.bottom - base[*j].rows_bottom).min(gap))
            .fold(self.bottom, f32::max)
    }
}

/// Recomputes every node's push and every frame's growth; true when anything moved.
pub fn keep_clear(graph: &mut CanvasGraph) -> bool {
    let gap = tk::size(Size::NodeRowGap);
    let base: Vec<Saved> = graph.nodes.iter().map(saved).collect();
    let frames: Vec<SavedFrame> = graph
        .frames
        .iter()
        .map(|f| {
            let (left, top) = (f.bounds.origin.x, f.bounds.origin.y);
            SavedFrame { left, right: left + f.bounds.size.width, top, bottom: top + f.bounds.size.height - f.grown }
        })
        .collect();
    let mut order: Vec<usize> = (0..base.len()).collect();
    order.sort_by(|a, b| base[*a].top.total_cmp(&base[*b].top).then(a.cmp(b)));
    let mut shift = vec![0.0f32; base.len()];
    // Nodes whose shown bottom is lower than their saved rows' bottom (only these can push, directly
    // or through a frame that held them): index and shown bottom.
    let mut pushers: Vec<(usize, f32)> = Vec::new();
    for &i in &order {
        let b = base[i];
        let mut s = 0.0f32;
        for &(j, bottom) in &pushers {
            let above = base[j];
            let d = b.top - above.rows_bottom;
            if above.right <= b.left || b.right <= above.left || d < 0.0 {
                continue;
            }
            s = s.max(bottom + d.min(gap) - b.top);
        }
        // A frame wholly above the node (every node it held is placed already) keeps it clear too.
        if !pushers.is_empty() {
            for f in frames.iter().filter(|f| f.bottom <= b.top && f.right > b.left && b.right > f.left) {
                s = s.max(f.shown_bottom(&base, &pushers, gap) + (b.top - f.bottom).min(gap) - b.top);
            }
        }
        shift[i] = s;
        let bottom = b.top + s + geometry::node_height(&graph.nodes[i]);
        if bottom > b.rows_bottom + 0.5 {
            pushers.push((i, bottom));
        }
    }
    let mut changed = false;
    for (i, node) in graph.nodes.iter_mut().enumerate() {
        if (node.shift - shift[i]).abs() > 0.01 {
            node.pos.y = base[i].top + shift[i];
            node.shift = shift[i];
            changed = true;
        }
    }
    for (frame, saved) in graph.frames.iter_mut().zip(&frames) {
        let shown = saved.shown_bottom(&base, &pushers, gap);
        let grown = if shown > saved.bottom + 0.01 { super::snap::round_up(shown - saved.top) - (saved.bottom - saved.top) } else { 0.0 };
        if (frame.grown - grown).abs() > 0.01 {
            frame.bounds.size.height = saved.bottom - saved.top + grown;
            frame.grown = grown;
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::editor::{Catalog, Editor};
    use std::collections::{HashMap, HashSet};
    use std::path::Path;

    /// Every shipped workflow opens with no node lying on another: saved positions leave room for the
    /// height its nodes have now (a node that gains inputs grows).
    #[test]
    fn shipped_workflows_open_without_overlaps() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut dirs = vec![root.join("examples"), root.join("assets/templates")];
        let packs: Vec<_> = std::fs::read_dir(root.join("python/plugins")).unwrap().flatten().map(|p| p.path()).collect();
        dirs.extend(packs.iter().map(|p| p.join("examples")));
        let (catalog, problem) = Catalog::open(Vec::new(), &packs, None);
        assert!(problem.is_none(), "{problem:?}");
        let catalog = std::sync::Arc::new(catalog);
        let mut bad = Vec::new();
        for file in dirs.iter().flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten()).map(|f| f.path()) {
            if file.extension().is_none_or(|e| e != "graft") {
                continue;
            }
            let doc = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
            let editor = Editor::new(doc, catalog.clone());
            let graph = super::super::project::project(&editor, &HashSet::new(), &HashMap::new(), &[]);
            for (i, a) in graph.nodes.iter().enumerate() {
                for b in &graph.nodes[i + 1..] {
                    if geometry::node_bounds(a).intersects(&geometry::node_bounds(b)) {
                        bad.push(format!("{}: {} on {}", file.file_name().unwrap().to_string_lossy(), a.id, b.id));
                    }
                }
            }
        }
        assert!(bad.is_empty(), "{} overlaps:\n{}", bad.len(), bad.join("\n"));
    }
}

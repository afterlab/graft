//! Graph > Tidy Up lays the selection (or the whole graph) out by its links, with the same code the Assistant's and
//! MCP's `tidy_workflow` use; Graph > Align lines selected nodes up or spaces them evenly. Each is one undo step;
//! locked nodes stay where they are.

use gpui_kit::*;
use graft_graph::arrange::{self, Arrange, Tidy};
use graft_graph::{EditOp, Transaction};
use graft_types::NodeId;

use super::geometry;
use super::labels::plural;
use super::view::CanvasView;
use crate::actions::AlignHow;

/// The least selected nodes an alignment, or an even spacing, needs.
pub(super) fn needs(how: AlignHow) -> usize {
    match how {
        AlignHow::SpaceAcross | AlignHow::SpaceDown => 3,
        _ => 2,
    }
}

/// How far each rectangle moves. The outermost ones stay: an alignment goes to them, an even spacing keeps them.
fn moves(rects: &[Bounds<f32>], how: AlignHow) -> Vec<[f32; 2]> {
    let across = matches!(how, AlignHow::Left | AlignHow::CentreAcross | AlignHow::Right | AlignHow::SpaceAcross);
    let span = |r: &Bounds<f32>| if across { (r.origin.x, r.size.width) } else { (r.origin.y, r.size.height) };
    let spans: Vec<(f32, f32)> = rects.iter().map(span).collect();
    let start = spans.iter().map(|s| s.0).fold(f32::INFINITY, f32::min);
    let end = spans.iter().map(|s| s.0 + s.1).fold(f32::NEG_INFINITY, f32::max);
    let to: Vec<f32> = match how {
        AlignHow::Left | AlignHow::Top => vec![start; spans.len()],
        AlignHow::Right | AlignHow::Bottom => spans.iter().map(|s| end - s.1).collect(),
        AlignHow::CentreAcross | AlignHow::CentreDown => spans.iter().map(|s| (start + end - s.1) / 2.0).collect(),
        AlignHow::SpaceAcross | AlignHow::SpaceDown => {
            let mut order: Vec<usize> = (0..spans.len()).collect();
            order.sort_by(|a, b| spans[*a].0.total_cmp(&spans[*b].0).then(a.cmp(b)));
            let gap = (end - start - spans.iter().map(|s| s.1).sum::<f32>()) / (spans.len().max(2) - 1) as f32;
            let mut at = start;
            let mut to = vec![0.0; spans.len()];
            for i in order {
                to[i] = at;
                at += spans[i].1 + gap;
            }
            to
        }
    };
    let by = spans.iter().zip(to).map(|(s, to)| (to - s.0).round());
    by.map(|d| if across { [d, 0.0] } else { [0.0, d] }).collect()
}

impl CanvasView {
    pub(super) fn align_nodes(&mut self, how: AlignHow, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        let locked = self.locked_among(&ids);
        let graph = self.shared.graph.borrow();
        let picked: Vec<(NodeId, Bounds<f32>, f32)> = ids
            .into_iter()
            .filter(|id| !locked.contains(id))
            .filter_map(|id| graph.find(id.as_str()).map(|i| (id, geometry::node_bounds(&graph.nodes[i as usize]), graph.nodes[i as usize].shift)))
            .collect();
        drop(graph);
        if picked.len() < needs(how) {
            self.notice(format!("Select {} or more nodes that are not locked", needs(how)));
            return cx.notify();
        }
        let rects: Vec<Bounds<f32>> = picked.iter().map(|p| p.1).collect();
        let scope = self.editor.scope().clone();
        // A node pushed down by one above that grew is saved where it is shown.
        let ops: Vec<EditOp> = picked
            .iter()
            .zip(moves(&rects, how))
            .filter(|(_, d)| *d != [0.0, 0.0])
            .map(|((id, _, shift), d)| EditOp::MoveNodes { scope: scope.clone(), ids: vec![id.clone()], delta: [d[0], d[1] + shift] })
            .collect();
        if ops.is_empty() {
            self.notice("They are lined up");
            return cx.notify();
        }
        let label = format!("{} {}", how.label(), plural(picked.len(), "node"));
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// The selected nodes, or all of them when fewer than two are selected.
    pub(super) fn tidy_up(&mut self, cx: &mut Context<Self>) {
        let mut picked = self.selected_nodes();
        if picked.len() < 2 {
            picked.clear();
        }
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let tidied = {
            let graph = self.shared.graph.borrow();
            // The size each card is drawn at.
            let size = |id: &NodeId| {
                let b = graph.find(id.as_str()).map(|i| geometry::node_bounds(&graph.nodes[i as usize]));
                b.map_or([0.0, 0.0], |b| [b.size.width, b.size.height])
            };
            let layout = Arrange { nodes: picked, ..Arrange::default() };
            arrange::tidy(&doc, &scope, &Tidy { moves: Vec::new(), layout: Some(layout), title: None, frames: Vec::new() }, &size)
        };
        match tidied {
            Ok(t) if t.ops.is_empty() => {
                self.notice("Already tidy");
                self.show_all(cx);
            }
            Ok(t) => {
                let gone: Vec<String> = t.frames.iter().filter(|f| f.what == arrange::FrameWhat::Removed).map(|f| format!("“{}”", f.title)).collect();
                if !gone.is_empty() {
                    self.notice(format!("Removed {} left without a use: {}", plural(gone.len(), "frame"), gone.join(", ")));
                }
                self.transact(Transaction { ops: t.ops, label: Some("Tidy up".into()), coalesce: None }, cx);
                self.show_all(cx);
            }
            Err(why) => self.notice(why),
        }
        cx.notify();
    }
}

#[cfg(test)]
mod tests {
    use super::{AlignHow, moves};
    use gpui_kit::{Bounds, point, size};

    fn at(x: f32, y: f32, w: f32, h: f32) -> Bounds<f32> {
        Bounds::new(point(x, y), size(w, h))
    }

    #[test]
    fn nodes_line_up_with_the_outermost_and_space_out_between_them() {
        let rects = [at(0.0, 0.0, 100.0, 50.0), at(130.0, 80.0, 50.0, 50.0), at(500.0, 20.0, 100.0, 50.0)];
        assert_eq!(moves(&rects, AlignHow::Left), [[0.0, 0.0], [-130.0, 0.0], [-500.0, 0.0]]);
        assert_eq!(moves(&rects, AlignHow::Right), [[500.0, 0.0], [420.0, 0.0], [0.0, 0.0]]);
        assert_eq!(moves(&rects, AlignHow::Top), [[0.0, 0.0], [0.0, -80.0], [0.0, -20.0]]);
        assert_eq!(moves(&rects, AlignHow::Bottom), [[0.0, 80.0], [0.0, 0.0], [0.0, 60.0]]);
        // 600 wide, 250 of it nodes: 175 between each pair, the outer two stay.
        assert_eq!(moves(&rects, AlignHow::SpaceAcross), [[0.0, 0.0], [145.0, 0.0], [0.0, 0.0]]);
        assert_eq!(moves(&rects, AlignHow::CentreDown)[1], [0.0, -40.0]);
    }
}

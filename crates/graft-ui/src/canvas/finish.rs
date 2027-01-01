//! What a finished gesture commits: a click selects, a marquee selects what it touches, a move is
//! one `MoveNodes`/`MoveReroutes`/`UpdateFrame` transaction (or an insert onto the wire it was
//! dropped on), a resize one `UpdateFrame`, and a wire drag connects, moves or drops a link, or
//! opens the palette filtered to what can take the wire when it ends on empty canvas.

use gpui_kit::*;
use graft_graph::{EditOp, Frame as DocFrame, Item, SelectOp, Transaction};
use graft_types::{FrameId, InPortRef, NodeId, OutPortRef, RerouteId};

use super::commit::{in_ref, out_ref};
use super::geometry;
use super::gesture::{Gesture, MoveDrag, Pending, ResizeDrag, ResizeTarget, WireDrag, resized};
use super::hit::Hit;
use super::labels::{self, plural};
use super::model::{Side, Socket};
use super::palette::PendingLink;
use super::project::{ADD_SOCKET, is_fixed};
use super::view::CanvasView;

impl CanvasView {
    pub(super) fn finish(&mut self, g: Gesture, at: Point<Pixels>, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        match g {
            Gesture::Pending(p) => self.click(p, window, cx),
            Gesture::Marquee { from, to, additive } => self.finish_marquee(from, to, additive, cx),
            // Let go over the Assistant: it gets the results, and the nodes stay where they were.
            Gesture::Move(m) if crate::assistant::drop_results(self.results_of(&m), window, cx) => self.refresh(cx),
            Gesture::Move(m) => self.finish_move(m, cx),
            Gesture::Resize(r) => self.finish_resize(&r, cx),
            Gesture::Wire(w) => self.finish_wire(w, at, canvas, window, cx),
            _ => {}
        }
    }

    fn click(&mut self, p: Pending, window: &mut Window, cx: &mut Context<Self>) {
        // A click on a subgraph socket's row makes it the one the keyboard renames, moves and removes.
        if let Hit::Node(ix) = p.hit {
            self.click_socket(ix, p.at, cx);
        }
        let item = match p.hit {
            Hit::Node(ix) | Hit::NodeSize(ix, _) => self.node_item(ix),
            Hit::Reroute(r) => self.reroute_item(r),
            Hit::FrameTitle(f) | Hit::FrameCorner(f) => self.frame_item(f),
            Hit::Wire(w) => self.link_item(w),
            Hit::Socket(s) => {
                let adds = self.shared.graph.borrow().nodes.get(s.node as usize).and_then(|n| n.port(s.side, s.index as usize)).is_some_and(|p| p.adds().is_some());
                if adds {
                    self.add_at(s, window, cx);
                }
                return;
            }
            Hit::Widget(_) => return,
            Hit::Canvas => None,
        };
        let op = match (item, p.extend) {
            (Some(i), true) => SelectOp::Toggle(vec![i]),
            (Some(i), false) => SelectOp::Set(vec![i]),
            (None, true) => return,
            (None, false) => SelectOp::Clear,
        };
        self.select(op, cx);
    }

    fn finish_marquee(&mut self, from: Point<f32>, to: Point<f32>, additive: bool, cx: &mut Context<Self>) {
        let rect = Bounds::from_corners(point(from.x.min(to.x), from.y.min(to.y)), point(from.x.max(to.x), from.y.max(to.y)));
        let graph = self.shared.graph.borrow();
        let scope = self.editor.scope().clone();
        let mut items: Vec<Item> = Vec::new();
        for n in graph.nodes.iter().filter(|n| !is_fixed(&n.id) && geometry::node_bounds(n).intersects(&rect)) {
            items.push(Item::Node(scope.clone(), NodeId::new(n.id.as_ref())));
        }
        for r in graph.reroutes.iter().filter(|r| rect.contains(&r.pos)) {
            items.push(Item::Reroute(scope.clone(), RerouteId::new(r.id.as_ref())));
        }
        for f in graph.frames.iter().filter(|f| rect.contains(&f.bounds.origin) && rect.contains(&f.bounds.bottom_right())) {
            items.push(Item::Frame(scope.clone(), FrameId::new(f.id.as_ref())));
        }
        drop(graph);
        self.log(format_args!("marquee {}", plural(items.len(), "item")));
        self.select(if additive { SelectOp::Add(items) } else { SelectOp::Set(items) }, cx);
    }

    /// The document frame behind view-model frame `ix`, moved to `rect`.
    fn doc_frame(&self, ix: u32, rect: Bounds<f32>) -> Option<(FrameId, DocFrame)> {
        let id = FrameId::new(self.shared.graph.borrow().frames.get(ix as usize)?.id.as_ref());
        let doc = self.editor.doc();
        let mut frame = doc.scope_layout(self.editor.scope())?.frames.get(&id)?.clone();
        frame.rect = [rect.origin.x, rect.origin.y, rect.size.width, rect.size.height];
        Some((id, frame))
    }

    fn finish_move(&mut self, m: MoveDrag, cx: &mut Context<Self>) {
        let d = [m.delta.x, m.delta.y];
        if d[0].abs() < f32::EPSILON && d[1].abs() < f32::EPSILON {
            self.refresh(cx);
            return;
        }
        let scope = self.editor.scope().clone();
        let graph = self.shared.graph.borrow();
        for (i, o) in &m.nodes {
            self.log(format_args!("moved {} to ({}, {}) snap={}", graph.nodes[*i as usize].id, o.x + d[0], o.y + d[1], self.snapping()));
        }
        let ids: Vec<NodeId> = m.nodes.iter().map(|(i, _)| NodeId::new(graph.nodes[*i as usize].id.as_ref())).collect();
        let reroutes: Vec<RerouteId> = m.reroutes.iter().map(|(i, _)| RerouteId::new(graph.reroutes[*i as usize].id.as_ref())).collect();
        let titles: Vec<String> = m.frames.iter().map(|(i, _)| graph.frames[*i as usize].title.to_string()).collect();
        let first_node = m.nodes.first().map(|(i, _)| graph.nodes[*i as usize].title.to_string());
        let settle = super::clearance::settle(&graph, m.nodes.iter().map(|(i, _)| *i), &scope);
        drop(graph);
        let mut ops = Vec::new();
        if !ids.is_empty() {
            ops.push(EditOp::MoveNodes { scope: scope.clone(), ids: ids.clone(), delta: d });
            ops.extend(settle);
        }
        if !reroutes.is_empty() {
            ops.push(EditOp::MoveReroutes { scope: scope.clone(), ids: reroutes.clone(), delta: d });
        }
        for (ix, origin) in &m.frames {
            let moved = Bounds::new(point(origin.origin.x + d[0], origin.origin.y + d[1]), origin.size);
            if let Some((id, frame)) = self.doc_frame(*ix, moved) {
                ops.push(EditOp::UpdateFrame { scope: scope.clone(), id, frame });
            }
        }
        let mut label = match (titles.first(), ids.len(), reroutes.as_slice()) {
            (Some(t), n, _) if n > 0 => format!("Move {} and {}", labels::frame(t), plural(n, "node")),
            (Some(t), _, _) => format!("Move {}", labels::frame(t)),
            (None, 0, [_]) => "Move reroute".to_owned(),
            (None, 0, rs) => format!("Move {}", plural(rs.len(), "reroute")),
            (None, 1, []) => format!("Move {}", first_node.unwrap_or_default()),
            (None, n, []) => format!("Move {}", plural(n, "node")),
            (None, n, rs) => format!("Move {} and {}", plural(n, "node"), plural(rs.len(), "reroute")),
        };
        if let (Some(w), [(ix, _)]) = (m.insert, m.nodes.as_slice())
            && let Some((more, insert_label)) = self.insert_ops(*ix, w)
        {
            ops.extend(more);
            label = insert_label;
        }
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// Connections that put node `ix` on wire `w`: the wire's source into the node's best-fitting
    /// input, the node's best-fitting output into the wire's input; the route stays on the first half.
    pub(super) fn insert_ops(&self, ix: u32, w: u32) -> Option<(Vec<EditOp>, String)> {
        let graph = self.shared.graph.borrow();
        let wire = graph.wires.get(w as usize)?.clone();
        let src = Socket { node: wire.from.0, side: Side::Output, index: wire.from.1 };
        let dst = Socket { node: wire.to.0, side: Side::Input, index: wire.to.1 };
        let node = &graph.nodes[ix as usize];
        let title = node.title.to_string();
        let (n_in, n_out) = (node.inputs.len(), node.outputs.len());
        drop(graph);
        let best = |side: Side, count: usize, other: Socket| {
            (0..count)
                .filter_map(|k| {
                    let s = Socket { node: ix, side, index: k as u16 };
                    self.connectable(s, other).filter(|c| c.is_allowed()).map(|c| (c.rank(), self.holds_part(s), k as u16))
                })
                .min()
                .map(|(_, _, k)| k)
        };
        let (input, output) = (best(Side::Input, n_in, src)?, best(Side::Output, n_out, dst)?);
        let graph = self.shared.graph.borrow();
        let scope = self.editor.scope().clone();
        let (from, to) = (out_ref(&graph, src.node, src.index), in_ref(&graph, dst.node, dst.index));
        let (mid_in, mid_out) = (in_ref(&graph, ix, input), out_ref(&graph, ix, output));
        let label = format!("Insert {title} on link to {}", labels::input(&graph, &to));
        let mut ops = vec![
            EditOp::Connect { scope: scope.clone(), from, to: mid_in.clone() },
            EditOp::Connect { scope: scope.clone(), from: mid_out, to: to.clone() },
        ];
        let via: Vec<RerouteId> = wire.route.iter().map(|r| RerouteId::new(graph.reroutes[*r as usize].id.as_ref())).collect();
        if !via.is_empty() {
            ops.push(EditOp::SetRoute { scope: scope.clone(), to: to.clone(), via: Vec::new() });
            ops.push(EditOp::SetRoute { scope, to: mid_in, via });
        }
        Some((ops, label))
    }

    fn finish_resize(&mut self, r: &ResizeDrag, cx: &mut Context<Self>) {
        let f = match r.target {
            ResizeTarget::Frame(f) => f,
            ResizeTarget::Node { ix, height } => return self.finish_node_resize(ix, height, cx),
        };
        let rect = resized(r);
        let Some((id, frame)) = self.doc_frame(f, rect) else { return };
        let label = format!("Resize {}", labels::frame(&frame.title));
        let op = EditOp::UpdateFrame { scope: self.editor.scope().clone(), id, frame };
        self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx);
    }

    fn finish_wire(&mut self, w: WireDrag, at: Point<Pixels>, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let graph = self.shared.graph.borrow();
        let picked_to: Option<InPortRef> = w.picked.map(|p| {
            let wire = &graph.wires[p as usize];
            in_ref(&graph, wire.to.0, wire.to.1)
        });
        let picked_name = picked_to.as_ref().map(|to| labels::input(&graph, to)).unwrap_or_default();
        let ends = |s: Socket| -> (OutPortRef, InPortRef) {
            let (o, i) = if w.fixed.side == Side::Output { (w.fixed, s) } else { (s, w.fixed) };
            (out_ref(&graph, o.node, o.index), in_ref(&graph, i.node, i.index))
        };
        if let Some(s) = w.snap {
            let (from, to) = ends(s);
            if let Some(edit) = [&from.port, &to.port].iter().any(|p| p.as_str() == ADD_SOCKET).then(|| self.new_socket(&from, &to)).flatten() {
                drop(graph);
                let before = picked_to.map(|to| EditOp::Disconnect { scope, to }).into_iter().collect();
                self.apply_socket(edit, before, cx);
                return;
            }
            let (from_name, to_name) = (labels::output(&graph, &from), labels::input(&graph, &to));
            drop(graph);
            let refused = self.connectable(w.fixed, s).is_none_or(|c| !c.is_allowed());
            if let Some(between) = refused.then(|| self.between_wired(w.fixed, s)).flatten() {
                return self.wire_between(&between, from, &to, picked_to, cx);
            }
            let (ops, label) = match picked_to {
                Some(old) if old == to => {
                    self.refresh(cx);
                    return;
                }
                Some(old) => (
                    vec![EditOp::Disconnect { scope: scope.clone(), to: old }, EditOp::Connect { scope, from, to }],
                    format!("Move link {from_name} from {picked_name} to {to_name}"),
                ),
                None => (vec![EditOp::Connect { scope, from, to }], format!("Connect {from_name} → {to_name}")),
            };
            self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
            return;
        }
        drop(graph);
        match self.hit_at(at, canvas) {
            Hit::Socket(s) if s.side != w.fixed.side && s.node != w.fixed.node => {
                let reason = match self.connectable(w.fixed, s) {
                    Some(graft_types::Connectable::No(m)) => m.to_string(),
                    _ => "this input cannot take a link".to_owned(),
                };
                self.notice(format!("Not connected: {reason}"));
                self.refresh(cx);
            }
            Hit::Node(_) | Hit::Widget(_) | Hit::Socket(_) if picked_to.is_none() => {
                self.notice("No input or output there takes this wire");
                self.refresh(cx);
            }
            _ => match picked_to {
                Some(to) => {
                    let label = format!("Disconnect {picked_name}");
                    self.transact(Transaction { ops: vec![EditOp::Disconnect { scope, to }], label: Some(label), coalesce: None }, cx);
                }
                None => {
                    let graph = self.shared.graph.borrow();
                    // The "+" row of a subgraph card has no type to look for nodes with.
                    let loose = graph.nodes[w.fixed.node as usize].port(w.fixed.side, w.fixed.index as usize).is_none_or(|p| p.name.as_ref() == ADD_SOCKET);
                    if loose {
                        drop(graph);
                        return self.refresh(cx);
                    }
                    let link = match w.fixed.side {
                        Side::Output => PendingLink::FromOutput(out_ref(&graph, w.fixed.node, w.fixed.index), graph.nodes[w.fixed.node as usize].outputs[w.fixed.index as usize].ty.clone()),
                        Side::Input => PendingLink::FromInput(in_ref(&graph, w.fixed.node, w.fixed.index), graph.nodes[w.fixed.node as usize].inputs[w.fixed.index as usize].port.ty.clone()),
                    };
                    drop(graph);
                    self.refresh(cx);
                    self.open_palette(at, Some(link), window, cx);
                }
            },
        }
    }
}

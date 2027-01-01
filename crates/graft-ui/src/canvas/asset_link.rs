//! The small node that puts a whole asset into a list of references (MiniMax H3's "References"): an asset that is dropped
//! on such a socket, chosen for it in its menu, or wired to it gets one in between by itself, in the same undo step.

use gpui_kit::*;
use graft_graph::{EditOp, GraphDoc, Input};
use graft_tokens::{self as tk, Size, Space};
use graft_types::{Bindings, InPortRef, NodeId, NodeTypeRef, OutPortRef, PortName, ReferenceShape, Type, connectable};

use super::geometry;
use super::model::{Side, Socket};
use super::palette::producing;
use super::view::CanvasView;

/// A node type that takes an asset into a list.
#[derive(Clone, Debug)]
pub(super) struct Between {
    ty: NodeTypeRef,
    title: String,
    /// The sockets for the asset and for the list so far, and the output with the longer list.
    asset: PortName,
    list: PortName,
    out: PortName,
}

/// What puts one of them into the workflow.
pub(super) struct Placed {
    pub ops: Vec<EditOp>,
    /// Left of it there is room for the Asset node.
    pub left: Point<f32>,
    pub asset: InPortRef,
}

impl CanvasView {
    /// The node an asset goes through into input `to`; none for an input that is no such list.
    pub(super) fn between(&self, to: Socket) -> Option<Between> {
        let want: Type = {
            let graph = self.shared.graph.borrow();
            graph.nodes.get(to.node as usize)?.inputs.get(to.index as usize)?.port.ty.clone()?
        };
        self.editor.catalog().entries().iter().find_map(|e| {
            let r = e.spec.references.as_ref().filter(|r| r.shape == ReferenceShape::Link)?;
            let (asset, list, out) = (r.asset.clone()?, r.input.clone()?, producing(&e.spec, &want)?);
            Some(Between { ty: e.ty.clone(), title: e.spec.title.clone(), asset, list, out })
        })
    }

    /// The same for a wire from the whole asset of output `from`.
    pub(super) fn between_wired(&self, from: Socket, to: Socket) -> Option<Between> {
        let (from, to) = if from.side == Side::Output { (from, to) } else { (to, from) };
        let carries = {
            let graph = self.shared.graph.borrow();
            graph.nodes.get(from.node as usize)?.outputs.get(from.index as usize)?.ty.clone()?
        };
        let between = self.between(to)?;
        let spec = self.editor.catalog().resolve(&between.ty)?;
        let port = spec.inputs.iter().find(|p| p.name == between.asset)?;
        connectable(&carries, &port.ty, &Bindings::default()).is_allowed().then_some(between)
    }

    /// The operations that put `between` in front of input `to`: what was wired there goes on through it. `taken`: an id
    /// that the same step gives to another node.
    pub(super) fn place_between(&self, between: &Between, to: &InPortRef, taken: Option<&NodeId>) -> Option<Placed> {
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let id = fresh(&doc, &scope, taken);
        let width = tk::size(Size::NodeCardWidth);
        let column = width + tk::size(Size::NodeColumnGap);
        let at = {
            let graph = self.shared.graph.borrow();
            let target = graph.nodes[graph.find(to.node.as_str())? as usize].pos;
            let mut at = point(target.x - column, target.y);
            // Under what stands there: an earlier one of these, or what feeds another input.
            let room = |at: Point<f32>| Bounds::new(point(at.x - column, at.y), size(column + width, tk::canvas::LINK_ROOM));
            while let Some(b) = graph.nodes.iter().map(geometry::node_bounds).find(|b| b.intersects(&room(at))) {
                at.y = super::snap::round_up(b.bottom() + tk::space(Space::Xl));
            }
            at
        };
        let before = match doc.node(&scope, &to.node).and_then(|n| n.inputs.get(&to.port)) {
            Some(Input::Link { from }) => Some(from.clone()),
            _ => None,
        };
        let input = |port: &PortName| InPortRef { node: id.clone(), port: port.clone() };
        let connect = |from: OutPortRef, to: InPortRef| EditOp::Connect { scope: scope.clone(), from, to };
        let mut ops = vec![EditOp::AddNode { scope: scope.clone(), id: Some(id.clone()), ty: between.ty.clone(), inputs: Default::default(), pos: Some([at.x, at.y]), title: None, props: Default::default() }];
        ops.extend(before.map(|from| connect(from, input(&between.list))));
        ops.push(connect(OutPortRef { node: id.clone(), port: between.out.clone() }, to.clone()));
        Some(Placed { ops, left: point(at.x - column, at.y), asset: input(&between.asset) })
    }

    /// A wire from an asset was let go on such a list.
    pub(super) fn wire_between(&mut self, between: &Between, from: OutPortRef, to: &InPortRef, before: Option<InPortRef>, cx: &mut Context<Self>) {
        let Some(placed) = self.place_between(between, to, None) else { return self.refresh(cx) };
        let scope = self.editor.scope().clone();
        let mut ops: Vec<EditOp> = before.map(|to| EditOp::Disconnect { scope: scope.clone(), to }).into_iter().collect();
        ops.extend(placed.ops);
        ops.push(EditOp::Connect { scope, from, to: placed.asset });
        let label = Some(format!("Connect through {}", between.title));
        self.transact(graft_graph::Transaction { ops, label, coalesce: None }, cx);
    }
}

/// A node id that is free and is not `taken`.
fn fresh(doc: &GraphDoc, scope: &graft_graph::Scope, taken: Option<&NodeId>) -> NodeId {
    loop {
        let id = doc.fresh_node_id(scope);
        if Some(&id) != taken {
            return id;
        }
    }
}

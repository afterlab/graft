//! Hit testing in one priority order: node resize corner > widget > socket > node right edge (resize,
//! for nodes that resize in width only) > reroute > node > frame (resize corner, then title band) >
//! wire > canvas. Everything is decided from token geometry, never from layout, so a
//! press on a control is the control's, a press on a card's header or body background moves the
//! node, and a press on a frame's body falls through to the canvas (marquee).

use gpui_kit::*;
use graft_tokens::{self as tk, Size};

use super::controls::number::Spot;
use super::controls::{Key, RowAct};
use super::geometry;
use super::model::{CanvasGraph, RowEdit, Side, Socket};
use super::view::CanvasView;
use super::viewport::Lod;
use super::wires::{self, Shape};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Hit {
    /// The control of an unlinked widget row on a live card: the widget owns the pointer.
    Widget(Key),
    Socket(Socket),
    Reroute(u32),
    Node(u32),
    /// A node's resize handle: its bottom-right corner, or its right edge.
    NodeSize(u32, Handle),
    /// The bottom-right resize corner of a frame.
    FrameCorner(u32),
    FrameTitle(u32),
    Wire(u32),
    Canvas,
}

#[derive(Clone, Copy, Default, PartialEq)]
pub struct Hover {
    pub node: Option<u32>,
    pub socket: Option<Socket>,
    pub wire: Option<u32>,
    /// The node whose hover card the pointer rests on (over its title or body, not a control).
    pub card: Option<u32>,
    /// The node whose info icon is under the pointer.
    pub info: Option<u32>,
    /// The wire under the pointer, or feeding the input socket under it: its hover card names the source.
    pub link: Option<u32>,
    /// A resize handle under the pointer: the node and handle (`u32::MAX` for a frame corner).
    pub resize: Option<(u32, super::hit::Handle)>,
    /// The row under the pointer, when it has buttons of its own (a painted card draws them then).
    pub row: Option<Socket>,
}

/// Which resize handle of a node a press is on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Handle {
    /// The bottom-right corner: width, and height for a node that resizes in height.
    Corner,
    /// The right edge: width only.
    Edge,
}

/// Graph-unit radius for a screen-px hit size at this zoom (never smaller than the graph size).
fn reach(token: Size, zoom: f32) -> f32 {
    tk::size(token) / 2.0 / zoom.min(1.0)
}

/// The sockets of node `ix` with their anchors.
pub fn sockets_of(graph: &CanvasGraph, ix: u32) -> impl Iterator<Item = (Socket, Point<f32>)> + '_ {
    let n = &graph.nodes[ix as usize];
    let outs = (0..n.outputs.len()).map(|k| (Side::Output, k));
    let ins = (0..n.inputs.len()).filter(|k| geometry::has_socket(n, *k)).map(|k| (Side::Input, k));
    outs.chain(ins).map(move |(side, k)| (Socket { node: ix, side, index: k as u16 }, geometry::socket_anchor(n, side, k)))
}

impl CanvasView {
    /// The shape wires are drawn in at the current zoom (hit-testing must agree with it).
    pub(super) fn wire_shape(&self) -> Shape {
        Shape::new(self.settings.wire_style, self.viewport.zoom)
    }

    /// What a press at `at` (window px) would act on.
    pub(super) fn hit_at(&self, at: Point<Pixels>, canvas: Bounds<Pixels>) -> Hit {
        let graph = self.shared.graph.borrow();
        let vp = self.viewport;
        let p = vp.to_graph(at, canvas);
        let lod = Lod::for_zoom(vp.zoom);
        let r = reach(Size::SnapRadius, vp.zoom);
        let near = Bounds::new(point(p.x - r, p.y - r), size(2.0 * r, 2.0 * r));
        // Topmost last, as painted: the selection above the rest.
        let mut candidates = self.shared.nodes.query(near);
        candidates.sort_by_key(|i| self.sel.nodes.contains(i));
        let node = candidates.iter().rev().copied().find(|i| geometry::node_bounds(&graph.nodes[*i as usize]).contains(&p));
        let handle = reach(Size::NodeResizeHandle, vp.zoom);
        let sizable = |i: &u32| {
            let n = &graph.nodes[*i as usize];
            !n.collapsed && !super::project::is_fixed(&n.id)
        };
        // The corner of the topmost node there (inside the card or just past it) wins over its controls.
        let corner = candidates.iter().rev().copied().filter(sizable).find(|i| {
            let b = geometry::node_bounds(&graph.nodes[*i as usize]);
            (b.right() - p.x).abs() <= handle && (b.bottom() - p.y).abs() <= handle && node.is_none_or(|top| top == *i)
        });
        if let Some(ix) = corner {
            return Hit::NodeSize(ix, Handle::Corner);
        }
        if lod != Lod::Silhouette {
            // The header's chevron and info icon are buttons of their own (a collapsed node's too).
            if let Some(ix) = node {
                let n = &graph.nodes[ix as usize];
                if geometry::chevron_rect(n).contains(&p) || geometry::info_rect(n).is_some_and(|b| b.contains(&p)) {
                    return Hit::Widget((ix, 0));
                }
            }
            if let Some(ix) = node.filter(|i| !graph.nodes[*i as usize].collapsed) {
                let n = &graph.nodes[ix as usize];
                // A changed row's reset button (shown while the row is hovered).
                if let Some(i) = (0..n.inputs.len()).find(|i| geometry::reset_rect(n, *i).is_some_and(|b| b.contains(&p))) {
                    return Hit::Widget((ix, i as u16));
                }
                // The remove and menu buttons of a part or a subgraph socket, and the "+" rows outside their socket.
                if let Some(act) = geometry::row_act_at(n, ix, p, reach(Size::NodeSocketHit, vp.zoom)) {
                    let (RowAct::Add(s) | RowAct::Remove(s) | RowAct::SocketMenu(s)) = act else { return Hit::Widget((ix, 0)) };
                    return Hit::Widget((ix, if s.side == Side::Input { s.index } else { 0 }));
                }
                for (i, row) in n.inputs.iter().enumerate() {
                    let open = row.widget.is_some() && graph.input_link(ix, i as u16).is_none() && geometry::input_visible(n, i);
                    if open && geometry::control_rect(n, i).contains(&p) {
                        return Hit::Widget((ix, i as u16));
                    }
                }
                // The fold row is a button of its own.
                if geometry::fold_rect(n).is_some_and(|b| b.contains(&p)) {
                    return Hit::Widget((ix, 0));
                }
                // A live media slot (player transport, wipe handle, mode switcher) owns the pointer.
                if lod == Lod::Full && self.media_slots.host(ix).is_some() && geometry::media_rect(n).is_some_and(|b| b.contains(&p)) {
                    return Hit::Widget((ix, 0));
                }
            }
            let socket_r = reach(Size::NodeSocketHit, vp.zoom);
            let socket = candidates
                .iter()
                .flat_map(|&i| sockets_of(&graph, i))
                .map(|(s, a)| (s, (a.x - p.x).hypot(a.y - p.y)))
                .filter(|(_, d)| *d <= socket_r)
                .min_by(|a, b| a.1.total_cmp(&b.1));
            if let Some((s, _)) = socket {
                return Hit::Socket(s);
            }
            // The right edge of a node that resizes in width only (under its title band).
            let edge = candidates.iter().rev().copied().filter(sizable).find(|i| {
                let n = &graph.nodes[*i as usize];
                let b = geometry::node_bounds(n);
                !super::rows::resizes_height(n)
                    && (b.right() - p.x).abs() <= handle / 2.0
                    && p.y > b.top() + geometry::title_band()
                    && p.y < b.bottom()
                    && node.is_none_or(|top| top == *i)
            });
            if let Some(ix) = edge {
                return Hit::NodeSize(ix, Handle::Edge);
            }
            let dot = reach(Size::NodeRerouteDot, vp.zoom).max(reach(Size::NodeSocketHit, vp.zoom));
            if let Some(i) = graph.reroutes.iter().position(|rr| (rr.pos.x - p.x).hypot(rr.pos.y - p.y) <= dot) {
                return Hit::Reroute(i as u32);
            }
        }
        if let Some(ix) = node {
            return Hit::Node(ix);
        }
        let corner = reach(Size::NodeSocketHit, vp.zoom);
        for (i, f) in graph.frames.iter().enumerate().rev() {
            let b = f.bounds;
            if (b.right() - p.x).abs() <= corner && (b.bottom() - p.y).abs() <= corner {
                return Hit::FrameCorner(i as u32);
            }
            let band = Bounds::new(b.origin, size(b.size.width, geometry::title_band()));
            if band.contains(&p) {
                return Hit::FrameTitle(i as u32);
            }
        }
        match self.wire_at(&graph, p) {
            Some(w) => Hit::Wire(w),
            None => Hit::Canvas,
        }
    }

    /// What a press at `at` does to a row of card `ix` (its buttons, the "+" row, the number of a slider).
    pub(super) fn row_act_at(&self, ix: u32, at: Point<Pixels>, canvas: Bounds<Pixels>) -> Option<RowAct> {
        let graph = self.shared.graph.borrow();
        let p = self.viewport.to_graph(at, canvas);
        let node = graph.nodes.get(ix as usize)?;
        let number = || (0..node.inputs.len()).find(|i| geometry::slider_number_rect(node, *i).is_some_and(|b| b.contains(&p)));
        geometry::row_act_at(node, ix, p, reach(Size::NodeSocketHit, self.viewport.zoom))
            .or_else(|| number().map(|i| RowAct::EditNumber(Spot::slider((ix, i as u16)))))
    }

    /// The drawn wire nearest to graph point `p` within the link hit width.
    pub(super) fn wire_at(&self, graph: &CanvasGraph, p: Point<f32>) -> Option<u32> {
        self.wire_near(graph, p, Size::NodeLinkHit)
    }

    /// The drawn wire nearest to `p` within half of `reach` (screen px).
    pub(super) fn wire_near(&self, graph: &CanvasGraph, p: Point<f32>, reach: Size) -> Option<u32> {
        self.wires_near(graph, p, reach).first().copied()
    }

    /// Drawn wires within half of `reach` (screen px) of `p`, nearest first.
    pub(super) fn wires_near(&self, graph: &CanvasGraph, p: Point<f32>, reach: Size) -> Vec<u32> {
        let limit = tk::size(reach) / 2.0 / self.viewport.zoom;
        let shape = self.wire_shape();
        let mut near: Vec<(u32, f32)> = self
            .shared
            .drawn_wires
            .borrow()
            .iter()
            .filter_map(|&i| graph.wires.get(i as usize).map(|w| (i, wires::distance(&wires::points(graph, w), p, shape))))
            .filter(|(_, d)| *d <= limit)
            .collect();
        near.sort_by(|a, b| a.1.total_cmp(&b.1));
        near.into_iter().map(|(i, _)| i).collect()
    }

    /// Hover state for drawing: the node under the pointer, the socket, else the wire.
    pub(super) fn hover_at(&self, at: Point<Pixels>, canvas: Bounds<Pixels>) -> Hover {
        let hit = self.hit_at(at, canvas);
        let graph = self.shared.graph.borrow();
        let p = self.viewport.to_graph(at, canvas);
        let node = match hit {
            Hit::Widget((ix, _)) | Hit::Node(ix) | Hit::NodeSize(ix, _) => Some(ix),
            _ => self.shared.nodes.query(Bounds::new(p, size(0.0, 0.0))).into_iter().rev().find(|i| geometry::node_bounds(&graph.nodes[*i as usize]).contains(&p)),
        };
        let socket = match hit {
            Hit::Socket(s) => Some(s),
            _ => None,
        };
        let wire = match hit {
            Hit::Wire(w) => Some(w),
            _ => None,
        };
        let card = match hit {
            Hit::Node(ix) => Some(ix),
            _ => None,
        };
        let on_card = if let Hit::Widget((ix, _)) = hit { Some(ix) } else { None };
        let info = on_card.filter(|ix| geometry::info_rect(&graph.nodes[*ix as usize]).is_some_and(|r| r.contains(&p)));
        let resize = match hit {
            Hit::NodeSize(ix, handle) => Some((ix, handle)),
            Hit::FrameCorner(_) => Some((u32::MAX, Handle::Corner)),
            _ => None,
        };
        let link = wire.or_else(|| {
            socket
                .filter(|s| s.side == Side::Input)
                .and_then(|s| graph.input_link(s.node, s.index))
        });
        let row = node.and_then(|ix| {
            let n = &graph.nodes[ix as usize];
            let (side, i) = geometry::row_at(n, p).filter(|(side, i)| n.port(*side, *i).is_some_and(|port| port.edit != RowEdit::None))?;
            Some(Socket { node: ix, side, index: i as u16 })
        });
        Hover {
            row,
            node,
            socket,
            wire,
            card,
            info,
            link,
            resize,
        }
    }
}

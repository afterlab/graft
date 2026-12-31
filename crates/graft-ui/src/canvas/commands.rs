//! Editing commands (keyboard shortcuts and context menus): clipboard, duplicate, delete, select
//! all, bypass and mute, group and ungroup with subgraph tabs, frames around the selection,
//! reroutes on links. Each command is one transaction with a history label.

use gpui_kit::*;
use graft_graph::{EditOp, Fragment, Frame as DocFrame, Item, NodeMode, Scope, SelectOp, Transaction};
use graft_tokens::{self as tk, Size};
use graft_types::{FrameId, NodeId, RerouteId, SubgraphId, TokenName};
use std::collections::BTreeMap;

use super::commit::in_ref;
use super::geometry;
use super::hit::Hit;
use super::labels::{self, plural};
use super::palette::PendingLink;
use super::project::is_fixed;
use super::view::CanvasView;
use super::viewport::Viewport;
use super::wires;

impl CanvasView {
    /// Selected nodes of the current scope, in document id order.
    pub(super) fn selected_nodes(&self) -> Vec<NodeId> {
        let scope = self.editor.scope();
        self.editor
            .selection()
            .items
            .iter()
            .filter_map(|i| match i {
                Item::Node(s, id) if s == scope && !is_fixed(id.as_str()) => Some(id.clone()),
                _ => None,
            })
            .collect()
    }

    /// One selected node by its title, several by count, for history labels.
    pub(super) fn named(&self, ids: &[NodeId]) -> String {
        labels::nodes(&self.shared.graph.borrow(), ids)
    }

    /// Where pasted and added nodes go: the pointer when it is over the canvas, else its centre.
    pub(super) fn drop_point(&self) -> Point<Pixels> {
        match self.shared.bounds.get() {
            Some(b) if b.contains(&self.pointer) => self.pointer,
            Some(b) => b.center(),
            None => self.pointer,
        }
    }

    pub(super) fn graph_point(&self, at: Point<Pixels>) -> Point<f32> {
        self.shared.bounds.get().map_or(self.viewport.center, |b| self.viewport.to_graph(at, b))
    }

    pub(super) fn copy(&mut self, cx: &mut Context<Self>) -> bool {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            self.notice("Select nodes to copy");
            return false;
        }
        let json = self.editor.with(|s| s.copy(self.editor.scope(), &ids)).to_json();
        cx.write_to_clipboard(ClipboardItem::new_string(json.clone()));
        self.clipboard = Some(json);
        self.log(format_args!("copied {}", plural(ids.len(), "node")));
        true
    }

    pub(super) fn cut(&mut self, cx: &mut Context<Self>) {
        let name = self.named(&self.selected_nodes());
        if self.copy(cx) {
            self.delete(false, &format!("Cut {name}"), cx);
        }
    }

    pub(super) fn paste(&mut self, cx: &mut Context<Self>) {
        if self.paste_media(cx) {
            return;
        }
        let system = cx.read_from_clipboard().and_then(|c| c.text()).and_then(|t| Fragment::from_json(&t).ok());
        let Some(fragment) = system.or_else(|| self.clipboard.as_deref().and_then(|t| Fragment::from_json(t).ok())) else {
            self.notice("The clipboard holds no Graft nodes");
            return;
        };
        let at = self.graph_point(self.drop_point());
        let n = fragment.nodes.len();
        self.paste_fragment(fragment, [at.x, at.y], format!("Paste {}", plural(n, "node")), cx);
    }

    pub(super) fn duplicate(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            self.notice("Select nodes to duplicate");
            return;
        }
        let fragment = self.editor.with(|s| s.copy(self.editor.scope(), &ids));
        let graph = self.shared.graph.borrow();
        let area = ids.iter().filter_map(|id| graph.find(id.as_str())).map(|i| geometry::node_bounds(&graph.nodes[i as usize])).reduce(|a, b| a.union(&b));
        drop(graph);
        // The copy goes beside the originals, in the nearest free spot (never on top of them; the view pans
        // to it when the view has none).
        let step = 2.0 * tk::size(Size::NodeGrid);
        let at = area.map_or([0.0, 0.0], |a| {
            let spot = self.free_spot(point(a.origin.x + step, a.origin.y + step), a.size);
            [spot.x, spot.y]
        });
        self.paste_fragment(fragment, at, format!("Duplicate {}", self.named(&ids)), cx);
    }

    fn paste_fragment(&mut self, fragment: Fragment, at: [f32; 2], label: String, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let op = EditOp::Paste { scope: scope.clone(), fragment, at: Some(self.placed(at)) };
        if let Some(applied) = self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx) {
            let added: Vec<Item> = applied.changes.nodes_added.into_iter().filter(|(s, _)| *s == scope).map(|(s, id)| Item::Node(s, id)).collect();
            self.select(SelectOp::Set(added), cx);
        }
    }

    /// Deletes the selection: nodes (`reconnect`: links spliced through where types allow),
    /// reroutes, frames and selected links. `label` "Delete" is replaced by a count.
    pub(super) fn delete(&mut self, reconnect: bool, label: &str, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let (mut nodes, mut reroutes, mut frames, mut links) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for item in &self.editor.selection().items {
            match item {
                Item::Node(s, id) if *s == scope && !is_fixed(id.as_str()) => nodes.push(id.clone()),
                Item::Reroute(s, id) if *s == scope => reroutes.push(id.clone()),
                Item::Frame(s, id) if *s == scope => frames.push(id.clone()),
                Item::Link(s, to) if *s == scope => links.push(to.clone()),
                _ => {}
            }
        }
        links.retain(|l| !nodes.contains(&l.node));
        let locked = self.locked_among(&nodes);
        if !locked.is_empty() {
            nodes.retain(|id| !locked.contains(id));
            self.refuse_locked(&locked);
        }
        let mut ops = Vec::new();
        let mut parts = Vec::new();
        if !nodes.is_empty() {
            parts.push(self.named(&nodes));
            ops.push(EditOp::RemoveNodes { scope: scope.clone(), ids: nodes, reconnect });
        }
        if !reroutes.is_empty() {
            parts.push(plural(reroutes.len(), "reroute"));
            ops.push(EditOp::RemoveReroutes { scope: scope.clone(), ids: reroutes });
        }
        if !frames.is_empty() {
            parts.push(plural(frames.len(), "frame"));
            ops.push(EditOp::RemoveFrames { scope: scope.clone(), ids: frames });
        }
        if !links.is_empty() {
            parts.push(plural(links.len(), "link"));
            ops.extend(links.into_iter().map(|to| EditOp::Disconnect { scope: scope.clone(), to }));
        }
        if ops.is_empty() {
            return;
        }
        let label = if label.starts_with("Delete") || label == "Dissolve" { format!("{label} {}", parts.join(", ")) } else { label.to_owned() };
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// The locked ones among nodes of the current scope.
    pub(super) fn locked_among(&self, ids: &[NodeId]) -> Vec<NodeId> {
        let locks = self.editor.locked_nodes(self.editor.scope());
        ids.iter().filter(|id| locks.contains(*id)).cloned().collect()
    }

    /// Locked nodes stay where they are and are not deleted: say so.
    pub(super) fn refuse_locked(&mut self, locked: &[NodeId]) {
        let verb = if locked.len() == 1 { "is" } else { "are" };
        let keys = crate::actions::action_shortcut(&crate::actions::LockNodes).map_or_else(String::new, |k| format!(" (unlock with {k})"));
        let msg = format!("{} {verb} locked{keys}", self.named(locked));
        self.notice(msg);
    }

    pub(super) fn select_all(&mut self, cx: &mut Context<Self>) {
        self.select(SelectOp::All(self.editor.scope().clone()), cx);
    }

    /// Escape: cancels a gesture, else closes a popup, else clears the selection.
    pub(super) fn escape(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.cancel_gesture(cx) || self.answer(false, window, cx) || self.close_control(window, cx) {
            return;
        }
        if self.context.is_some() {
            self.close_context(window, cx);
        } else if self.palette.is_some() {
            self.close_palette(window, cx);
        } else if self.menu.is_some() {
            self.close_menu(window, cx);
        } else if !self.editor.selection().items.is_empty() {
            self.select(SelectOp::Clear, cx);
        } else if self.socket.take().is_some() {
            cx.notify();
        } else {
            // Nothing on the canvas wanted it: Esc stops the runs (the shell decides).
            cx.emit(super::events::CanvasEvent::EscapeUnused);
        }
    }

    pub(super) fn toggle_mode(&mut self, mode: NodeMode, cx: &mut Context<Self>) {
        // Only frames selected: the frames' modes (Z1).
        if self.toggle_selected_frames(mode, cx) {
            return;
        }
        let ids = self.selected_nodes();
        if ids.is_empty() {
            return;
        }
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let all = ids.iter().all(|id| doc.node(&scope, id).is_some_and(|n| n.mode == mode));
        let (mode, verb) = match (all, mode) {
            (true, _) => (NodeMode::Active, "Activate"),
            (false, NodeMode::Bypass) => (mode, "Bypass"),
            (false, _) => (mode, "Mute"),
        };
        let label = format!("{verb} {}", self.named(&ids));
        self.transact(Transaction { ops: vec![EditOp::SetNodeMode { scope, ids, mode }], label: Some(label), coalesce: None }, cx);
    }

    /// Collapses the selected nodes into a new group (subgraph call). A locked node can't leave
    /// its scope, so a selection that holds one is refused as a whole, with the lock notice.
    pub(super) fn group(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            self.notice("Select nodes to convert to a subgraph");
            return;
        }
        let locked = self.locked_among(&ids);
        if !locked.is_empty() {
            self.refuse_locked(&locked);
            return;
        }
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let (call, subgraph): (NodeId, SubgraphId) = (doc.fresh_node_id(&scope), doc.fresh_subgraph_id());
        let label = format!("Convert {} to a subgraph", self.named(&ids));
        let op = EditOp::CollapseToSubgraph { scope: scope.clone(), ids, subgraph: Some(subgraph), call: Some(call.clone()), title: "Subgraph".into() };
        if self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx).is_some() {
            self.select(SelectOp::Set(vec![Item::Node(scope, call)]), cx);
            self.name_new = true;
        }
    }

    /// Expands the selected groups back into their nodes. A locked group is refused as a whole,
    /// with the lock notice, as Group and Delete are.
    pub(super) fn ungroup(&mut self, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let calls: Vec<NodeId> = self
            .selected_nodes()
            .into_iter()
            .filter(|id| doc.node(&scope, id).is_some_and(|n| matches!(n.ty, graft_types::NodeTypeRef::Subgraph(_))))
            .collect();
        if calls.is_empty() {
            self.notice("Select a subgraph node to unpack");
            return;
        }
        // Expanding a call removes the call node, so a locked group is refused like Delete.
        let locked = self.locked_among(&calls);
        if !locked.is_empty() {
            self.refuse_locked(&locked);
            return;
        }
        let label = format!("Unpack {}", plural(calls.len(), "subgraph"));
        let ops = calls.into_iter().map(|id| EditOp::ExpandSubgraphCall { scope: scope.clone(), id, ids: BTreeMap::new() }).collect();
        if let Some(applied) = self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx) {
            let added: Vec<Item> = applied.changes.nodes_added.into_iter().filter(|(s, _)| *s == scope).map(|(s, id)| Item::Node(s, id)).collect();
            self.select(SelectOp::Set(added), cx);
        }
    }

    /// A frame around the selected nodes, with room for its title band.
    pub(super) fn frame_selection(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        let graph = self.shared.graph.borrow();
        let bounds = ids.iter().filter_map(|id| graph.find(id.as_str())).map(|i| geometry::node_bounds(&graph.nodes[i as usize])).reduce(|a, b| a.union(&b));
        let label_n = (graph.frames.len() % 8 + 1) as u8;
        drop(graph);
        let Some(b) = bounds else {
            self.notice("Select nodes to frame");
            return;
        };
        let rect = self.frame_around(b);
        let scope = self.editor.scope().clone();
        let id: FrameId = self.editor.doc().fresh_frame_id(&scope);
        let frame = DocFrame { rect, title: "Frame".into(), color: TokenName::new(format!("label{label_n}")), locked: false, mode: Default::default(), extra: Default::default() };
        let label = format!("Frame {}", self.named(&ids));
        let op = EditOp::AddFrame { scope: scope.clone(), id: Some(id.clone()), frame };
        if self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx).is_some() {
            self.select(SelectOp::Set(vec![Item::Frame(scope, id)]), cx);
            self.name_new = true;
        }
    }

    /// A reroute on wire `w` at graph point `p`, placed in the route between the dots around it.
    pub(super) fn add_reroute(&mut self, w: u32, p: Point<f32>, cx: &mut Context<Self>) {
        let graph = self.shared.graph.borrow();
        let Some(wire) = graph.wires.get(w as usize) else { return };
        let to = in_ref(&graph, wire.to.0, wire.to.1);
        let label = format!("Add reroute on link to {}", labels::input(&graph, &to));
        let pts = wires::points(&graph, wire);
        let shape = self.wire_shape();
        let near = |i: usize| wires::distance(&pts[i..i + 2], p, shape);
        let segment = (0..pts.len() - 1).min_by(|&a, &b| near(a).total_cmp(&near(b))).unwrap_or(0);
        let mut via: Vec<RerouteId> = wire.route.iter().map(|r| RerouteId::new(graph.reroutes[*r as usize].id.as_ref())).collect();
        drop(graph);
        let scope = self.editor.scope().clone();
        let id = self.editor.doc().fresh_reroute_id(&scope);
        via.insert(segment.min(via.len()), id.clone());
        let ops = vec![EditOp::AddReroute { scope: scope.clone(), id: Some(id.clone()), pos: [p.x, p.y] }, EditOp::SetRoute { scope: scope.clone(), to: to.clone(), via }];
        if self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx).is_some() {
            self.select(SelectOp::Set(vec![Item::Reroute(scope, id)]), cx);
        }
    }

    pub(super) fn delete_link(&mut self, w: u32, cx: &mut Context<Self>) {
        let graph = self.shared.graph.borrow();
        let Some(wire) = graph.wires.get(w as usize) else { return };
        let to = in_ref(&graph, wire.to.0, wire.to.1);
        let label = format!("Delete link to {}", labels::input(&graph, &to));
        drop(graph);
        self.transact(Transaction { ops: vec![EditOp::Disconnect { scope: self.editor.scope().clone(), to }], label: Some(label), coalesce: None }, cx);
    }

    /// The palette's pending insert for wire `w`.
    pub(super) fn link_pending(&self, w: u32) -> Option<PendingLink> {
        let graph = self.shared.graph.borrow();
        let wire = graph.wires.get(w as usize)?;
        let ty = graph.nodes[wire.from.0 as usize].outputs[wire.from.1 as usize].ty.clone();
        Some(PendingLink::OnLink(in_ref(&graph, wire.to.0, wire.to.1), ty))
    }

    /// Double click: on a wire adds a reroute, on a node or frame title renames it in place, on a
    /// subgraph node's body opens its tab, on empty canvas opens the node search.
    pub(super) fn double_click(&mut self, hit: Hit, at: Point<Pixels>, canvas: Bounds<Pixels>, window: &mut Window, cx: &mut Context<Self>) -> bool {
        match hit {
            // A double-click on empty canvas opens the node palette at the pointer.
            Hit::Canvas => {
                self.open_palette(at, None, window, cx);
                true
            }
            Hit::NodeSize(ix, _) => {
                self.reset_size(ix, cx);
                true
            }
            // A double-click on a frame title renames the frame in place.
            Hit::FrameTitle(f) => {
                self.open_frame_rename(f, window, cx);
                true
            }
            Hit::Wire(w) => {
                let p = self.viewport.to_graph(at, canvas);
                self.add_reroute(w, p, cx);
                true
            }
            // A double-click on a node's title band renames it in place (a subgraph node too);
            // elsewhere on a subgraph node it opens the subgraph.
            Hit::Node(ix) if self.on_title(ix, at, canvas) && !is_fixed(&self.shared.graph.borrow().nodes[ix as usize].id) => {
                let id = NodeId::new(self.shared.graph.borrow().nodes[ix as usize].id.as_ref());
                self.select(SelectOp::Set(vec![Item::Node(self.editor.scope().clone(), id)]), cx);
                self.open_rename(window, cx);
                true
            }
            Hit::Node(ix) if self.shared.graph.borrow().nodes[ix as usize].call.is_some() && !self.on_result(ix, at, canvas) => {
                self.open_group(ix, cx);
                true
            }
            _ => false,
        }
    }

    /// Whether screen point `at` lies on node `ix`'s title band.
    fn on_title(&self, ix: u32, at: Point<Pixels>, canvas: Bounds<Pixels>) -> bool {
        let p = self.viewport.to_graph(at, canvas);
        let graph = self.shared.graph.borrow();
        let n = &graph.nodes[ix as usize];
        p.y >= n.pos.y && p.y <= n.pos.y + geometry::title_band()
    }

    /// Whether screen point `at` lies on the result shown on node `ix`: a double click there opens its file.
    fn on_result(&self, ix: u32, at: Point<Pixels>, canvas: Bounds<Pixels>) -> bool {
        let p = self.viewport.to_graph(at, canvas);
        self.media_slots.host(ix).is_some() && geometry::media_rect(&self.shared.graph.borrow().nodes[ix as usize]).is_some_and(|b| b.contains(&p))
    }

    /// Opens the subgraph a subgraph node calls in its own tab.
    pub(super) fn open_group(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some(call) = self.shared.graph.borrow().nodes.get(ix as usize).and_then(|n| n.call.clone()) else { return };
        self.show_scope(Scope::Subgraph(SubgraphId::new(call.as_ref())), cx);
    }

    /// Switches the canvas to a scope's tab, keeping each tab's own view.
    pub(super) fn show_scope(&mut self, scope: Scope, cx: &mut Context<Self>) {
        if *self.editor.scope() == scope {
            return;
        }
        self.cancel_gesture(cx);
        self.views.insert(self.editor.scope().clone(), self.viewport);
        self.editor.open_scope(scope.clone());
        match self.views.get(&scope) {
            Some(v) => self.viewport = *v,
            None => {
                self.viewport = Viewport { zoom: self.viewport.zoom, ..Viewport::default() };
                self.pending_fit = true;
            }
        }
        let title = self.editor.scope_title(&scope);
        self.log(format_args!("tab {title}"));
        self.refresh(cx);
    }
}

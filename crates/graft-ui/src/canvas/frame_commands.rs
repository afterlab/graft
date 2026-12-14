//! The frame context menu's commands: fit to contents, select contents, lock, convert to a
//! subgraph, remove the frame (keeping its nodes), delete it with its contents, colour, rename, and
//! the frame modes (bypass or mute everything inside, also from the frames panel and the shortcuts).
//! Each is one undoable transaction on the document. A frame's contents are the nodes that lie
//! wholly inside it (as a frame drag carries them).

use gpui_kit::*;
use graft_graph::{EditOp, Frame as DocFrame, FrameMode, Item, NodeMode, SelectOp, Transaction};
use graft_tokens as tk;
use graft_types::{FrameId, NodeId, SubgraphId, TokenName};

use super::geometry;
use super::labels;
use super::project::is_fixed;
use super::view::CanvasView;
use super::viewport::Viewport;

/// One frame of the current scope as the frames panel lists it.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct FrameRow {
    pub id: FrameId,
    pub title: String,
    pub label: u8,
    pub mode: FrameMode,
    /// The nodes whose innermost frame this is.
    pub members: usize,
}

impl CanvasView {
    /// The document frame behind view-model frame `ix`.
    pub(super) fn doc_frame_of(&self, ix: u32) -> Option<(FrameId, DocFrame)> {
        let id = FrameId::new(self.shared.graph.borrow().frames.get(ix as usize)?.id.as_ref());
        let doc = self.editor.doc();
        let frame = doc.scope_layout(self.editor.scope())?.frames.get(&id)?.clone();
        Some((id, frame))
    }

    /// The nodes wholly inside frame `ix`.
    pub(super) fn frame_contents(&self, ix: u32) -> Vec<NodeId> {
        let graph = self.shared.graph.borrow();
        let Some(f) = graph.frames.get(ix as usize).map(|f| f.bounds) else { return Vec::new() };
        graph
            .nodes
            .iter()
            .filter(|n| !is_fixed(&n.id))
            .filter(|n| {
                let b = geometry::node_bounds(n);
                f.contains(&b.origin) && f.contains(&b.bottom_right())
            })
            .map(|n| NodeId::new(n.id.as_ref()))
            .collect()
    }

    /// The one frame selected (with no nodes): what Rename and the frame colour menu act on.
    pub(super) fn selected_frame(&self) -> Option<u32> {
        (self.sel.frames.len() == 1 && self.selected_nodes().is_empty()).then(|| self.sel.frames.iter().copied().next()).flatten()
    }

    fn frame_title(&self, ix: u32) -> String {
        self.shared.graph.borrow().frames.get(ix as usize).map(|f| labels::frame(&f.title)).unwrap_or_default()
    }

    fn update_frame(&mut self, ix: u32, label: String, change: impl FnOnce(&mut DocFrame), cx: &mut Context<Self>) {
        let Some((id, mut frame)) = self.doc_frame_of(ix) else { return };
        change(&mut frame);
        let op = EditOp::UpdateFrame { scope: self.editor.scope().clone(), id, frame };
        self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx);
    }

    /// Fit to Contents: the frame hugs the nodes inside it, with room for its title band, rounded outward to
    /// the grid while snapping is on.
    pub(super) fn fit_frame(&mut self, ix: u32, cx: &mut Context<Self>) {
        let ids = self.frame_contents(ix);
        let bounds = {
            let graph = self.shared.graph.borrow();
            ids.iter().filter_map(|id| graph.find(id.as_str())).map(|i| geometry::node_bounds(&graph.nodes[i as usize])).reduce(|a, b| a.union(&b))
        };
        let Some(b) = bounds else {
            self.notice("The frame holds no nodes");
            return;
        };
        let rect = self.frame_around(b);
        let label = format!("Fit {} to its contents", self.frame_title(ix));
        self.update_frame(ix, label, |f| f.rect = rect, cx);
    }

    /// Select Contents: the nodes inside the frame become the selection.
    pub(super) fn select_frame_contents(&mut self, ix: u32, cx: &mut Context<Self>) {
        let scope = self.editor.scope().clone();
        let items: Vec<Item> = self.frame_contents(ix).into_iter().map(|id| Item::Node(scope.clone(), id)).collect();
        self.select(SelectOp::Set(items), cx);
    }

    /// Lock (or unlock): a locked frame does not move or resize.
    pub(super) fn lock_frame(&mut self, ix: u32, lock: bool, cx: &mut Context<Self>) {
        let label = format!("{} {}", if lock { "Lock" } else { "Unlock" }, self.frame_title(ix));
        self.update_frame(ix, label, |f| f.locked = lock, cx);
    }

    /// Colour: one of the node label colours.
    pub(super) fn colour_frame(&mut self, ix: u32, n: u8, cx: &mut Context<Self>) {
        let name = tk::canvas::LABEL_NAMES.get(usize::from(n.clamp(1, 8)) - 1).copied().unwrap_or_default();
        let label = format!("Colour {} {name}", self.frame_title(ix));
        self.update_frame(ix, label, |f| f.color = TokenName::new(format!("label{n}")), cx);
    }

    /// Rename: a new title (an empty one keeps "Frame").
    pub(super) fn rename_frame(&mut self, id: &FrameId, text: &str, cx: &mut Context<Self>) {
        let ix = self.shared.graph.borrow().frames.iter().position(|f| f.id.as_ref() == id.as_str());
        let Some(ix) = ix.map(|i| i as u32) else { return };
        let title = if text.is_empty() { "Frame".to_owned() } else { text.to_owned() };
        let old = self.frame_title(ix);
        if old == labels::frame(&title) {
            return;
        }
        let label = format!("Rename {old} to {title}");
        self.update_frame(ix, label, |f| f.title = title, cx);
    }

    /// Convert to Subgraph: the nodes inside become one subgraph node titled like the frame; the
    /// frame goes. A locked node inside refuses it as a whole.
    pub(super) fn convert_frame(&mut self, ix: u32, cx: &mut Context<Self>) {
        let ids = self.frame_contents(ix);
        if ids.is_empty() {
            self.notice("The frame holds no nodes");
            return;
        }
        let locked = self.locked_among(&ids);
        if !locked.is_empty() {
            self.refuse_locked(&locked);
            return;
        }
        let Some((fid, frame)) = self.doc_frame_of(ix) else { return };
        let scope = self.editor.scope().clone();
        let doc = self.editor.doc();
        let (call, subgraph): (NodeId, SubgraphId) = (doc.fresh_node_id(&scope), doc.fresh_subgraph_id());
        let label = format!("Convert {} to a subgraph", self.frame_title(ix));
        let ops = vec![
            EditOp::CollapseToSubgraph { scope: scope.clone(), ids, subgraph: Some(subgraph), call: Some(call.clone()), title: frame.title.clone() },
            EditOp::RemoveFrames { scope: scope.clone(), ids: vec![fid] },
        ];
        if self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx).is_some() {
            self.select(SelectOp::Set(vec![Item::Node(scope, call)]), cx);
        }
    }

    /// Remove Frame: the frame goes, its nodes stay.
    pub(super) fn remove_frame(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some((id, _)) = self.doc_frame_of(ix) else { return };
        let label = format!("Remove {}", self.frame_title(ix));
        let op = EditOp::RemoveFrames { scope: self.editor.scope().clone(), ids: vec![id] };
        self.transact(Transaction { ops: vec![op], label: Some(label), coalesce: None }, cx);
    }

    /// Delete Frame and Contents: the frame and every node inside it. A locked node inside refuses
    /// it as a whole.
    pub(super) fn delete_frame_and_contents(&mut self, ix: u32, cx: &mut Context<Self>) {
        let ids = self.frame_contents(ix);
        let locked = self.locked_among(&ids);
        if !locked.is_empty() {
            self.refuse_locked(&locked);
            return;
        }
        let Some((fid, _)) = self.doc_frame_of(ix) else { return };
        let scope = self.editor.scope().clone();
        let label = format!("Delete {} and its contents", self.frame_title(ix));
        let mut ops = Vec::new();
        if !ids.is_empty() {
            ops.push(EditOp::RemoveNodes { scope: scope.clone(), ids, reconnect: false });
        }
        ops.push(EditOp::RemoveFrames { scope, ids: vec![fid] });
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// The frames of the current scope, top to bottom then left to right, for the frames panel.
    pub(super) fn frame_rows(&self) -> Vec<FrameRow> {
        let doc = self.editor.doc();
        let Some(layout) = doc.scope_layout(self.editor.scope()) else { return Vec::new() };
        let members = layout.frame_members();
        let mut rows: Vec<(f32, f32, FrameRow)> = layout
            .frames
            .iter()
            .map(|(id, f)| {
                let row = FrameRow {
                    id: id.clone(),
                    title: labels::frame(&f.title),
                    label: super::project::label_index(&f.color).unwrap_or(1),
                    mode: f.mode,
                    members: members.values().filter(|m| *m == id).count(),
                };
                (f.rect[1], f.rect[0], row)
            })
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));
        rows.into_iter().map(|(_, _, r)| r).collect()
    }

    /// Bypass or mute the frames `ids` of the current scope; when every one of them already has `mode`,
    /// they go back to active. One undo entry.
    pub(super) fn toggle_frames_mode(&mut self, ids: &[FrameId], mode: FrameMode, cx: &mut Context<Self>) {
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let Some(layout) = doc.scope_layout(&scope) else { return };
        let frames: Vec<(FrameId, DocFrame)> = ids.iter().filter_map(|id| Some((id.clone(), layout.frames.get(id)?.clone()))).collect();
        if frames.is_empty() {
            return;
        }
        let target = if frames.iter().all(|(_, f)| f.mode == mode) { FrameMode::Active } else { mode };
        let verb = match target {
            FrameMode::Active => "Activate",
            FrameMode::Bypass => "Bypass",
            FrameMode::Mute => "Mute",
        };
        let named = match frames.as_slice() {
            [(_, f)] => labels::frame(&f.title),
            many => format!("{} frames", many.len()),
        };
        let ops: Vec<EditOp> = frames
            .into_iter()
            .filter(|(_, f)| f.mode != target)
            .map(|(id, mut frame)| {
                frame.mode = target;
                EditOp::UpdateFrame { scope: scope.clone(), id, frame }
            })
            .collect();
        self.transact(Transaction { ops, label: Some(format!("{verb} {named}")), coalesce: None }, cx);
    }

    /// Bypass or Mute (shortcut or menu) with only frames selected acts on those frames. False when nodes
    /// are selected or no frame is, so the nodes' own toggle runs.
    pub(super) fn toggle_selected_frames(&mut self, mode: NodeMode, cx: &mut Context<Self>) -> bool {
        if !self.selected_nodes().is_empty() || self.sel.frames.is_empty() {
            return false;
        }
        let ids: Vec<FrameId> = {
            let graph = self.shared.graph.borrow();
            self.sel.frames.iter().filter_map(|ix| graph.frames.get(*ix as usize)).map(|f| FrameId::new(f.id.as_ref())).collect()
        };
        let mode = if mode == NodeMode::Bypass { FrameMode::Bypass } else { FrameMode::Mute };
        self.toggle_frames_mode(&ids, mode, cx);
        true
    }

    /// Jump to a frame: it becomes the selection and the view fits it.
    pub(super) fn jump_to_frame(&mut self, id: &FrameId, cx: &mut Context<Self>) {
        let bounds = {
            let graph = self.shared.graph.borrow();
            graph.find_frame(id.as_str()).and_then(|ix| graph.frames.get(ix as usize)).map(|f| f.bounds)
        };
        let Some(bounds) = bounds else { return };
        self.select(SelectOp::Set(vec![Item::Frame(self.editor.scope().clone(), id.clone())]), cx);
        if let Some(canvas) = self.shared.bounds.get() {
            self.viewport = Viewport::fit(bounds, canvas);
            self.auto_fit = None;
        }
        cx.notify();
    }
}

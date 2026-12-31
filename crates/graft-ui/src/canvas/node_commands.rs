//! Node menu commands beyond the clipboard: colour, collapse, lock and dissolve, each one
//! transaction with a history label, plus View › Wire style and View › Minimap (kept in the canvas
//! settings) and the actions that run them from the keymap.

use gpui_kit::*;
use graft_graph::{EditOp, NodeLayout, Transaction};
use graft_types::{NodeId, TokenName};

use super::settings;
use super::view::CanvasView;
use super::wires::WireStyle;
use crate::actions;

/// The document value of a node colour: label colour `n` is the token `labeln`, none clears it.
/// Node colours live in the layout's `color` field and are written with core's `SetNodeColor`.
pub fn colour_token(label: Option<u8>) -> Option<TokenName> {
    label.map(|n| TokenName::new(format!("label{n}")))
}

impl CanvasView {
    /// The node actions of the canvas keymap and the View items (bound on the canvas root).
    pub(super) fn node_actions(&self, root: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        root.on_action(cx.listener(|this, _: &actions::RenameNode, window, cx| this.open_rename(window, cx)))
            .on_action(cx.listener(|this, _: &actions::FindNode, window, cx| this.open_find(window, cx)))
            .on_action(cx.listener(|this, _: &actions::LockNodes, _, cx| this.toggle_lock(cx)))
            .on_action(cx.listener(|this, _: &actions::CollapseNodes, _, cx| this.toggle_collapse(cx)))
            .on_action(cx.listener(|this, _: &actions::ResetNodeDefaults, _, cx| this.reset_to_defaults(cx)))
            .on_action(cx.listener(|this, _: &actions::DissolveNodes, _, cx| this.dissolve(cx)))
            .on_action(cx.listener(|this, _: &actions::WireStyleSpline, _, cx| this.set_wire_style(WireStyle::Spline, cx)))
            .on_action(cx.listener(|this, _: &actions::WireStyleAngled, _, cx| this.set_wire_style(WireStyle::Angled, cx)))
            .on_action(cx.listener(|this, _: &actions::WireStyleStraight, _, cx| this.set_wire_style(WireStyle::Straight, cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleMinimap, _, cx| this.toggle_minimap(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleRunWidget, _, cx| this.toggle_run_widget(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleZoomControls, _, cx| this.toggle_controls(cx)))
            .on_action(cx.listener(|this, a: &actions::SetMinimapPlace, _, cx| {
                this.set_minimap_place(a.place, cx);
            }))
            .on_action(cx.listener(|this, _: &actions::ToggleSnap, _, cx| this.toggle_snap(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleGrid, _, cx| this.toggle_grid(cx)))
            .on_action(cx.listener(|this, _: &actions::AlignToGrid, _, cx| this.align_to_grid(cx)))
            .on_action(cx.listener(|this, _: &actions::TidyUp, _, cx| this.tidy_up(cx)))
            .on_action(cx.listener(|this, _: &actions::LargePrompt, window, cx| this.open_large_prompt(None, window, cx)))
            .on_action(cx.listener(|this, a: &actions::AlignNodes, _, cx| this.align_nodes(a.how, cx)))
            .on_action(cx.listener(|this, _: &actions::AddPart, window, cx| this.add_part(window, cx)))
            .on_action(cx.listener(|this, _: &actions::RemovePart, window, cx| this.remove_part(window, cx)))
            .on_action(cx.listener(|this, _: &actions::NextSocket, _, cx| this.step_socket(1, cx)))
            .on_action(cx.listener(|this, _: &actions::OpenSocket, window, cx| this.open_lit_socket(window, cx)))
            .on_action(cx.listener(|this, _: &actions::NodeBefore, _, cx| this.go_along_wire(false, cx)))
            .on_action(cx.listener(|this, _: &actions::NodeAfter, _, cx| this.go_along_wire(true, cx)))
            .on_action(cx.listener(|this, _: &actions::SocketUp, _, cx| this.move_lit_socket(-1, cx)))
            .on_action(cx.listener(|this, _: &actions::SocketDown, _, cx| this.move_lit_socket(1, cx)))
            .on_action(cx.listener(|this, _: &actions::NudgeLeft, _, cx| this.nudge(-1.0, 0.0, cx)))
            .on_action(cx.listener(|this, _: &actions::NudgeRight, _, cx| this.nudge(1.0, 0.0, cx)))
            .on_action(cx.listener(|this, _: &actions::NudgeUp, _, cx| this.nudge(0.0, -1.0, cx)))
            .on_action(cx.listener(|this, _: &actions::NudgeDown, _, cx| this.nudge(0.0, 1.0, cx)))
    }

    /// One `SetNodeLayout` per node with `change` applied to its layout (a node placed
    /// automatically gets one from where the canvas shows it).
    fn layout_ops(&self, ids: &[NodeId], change: impl Fn(&mut NodeLayout)) -> Vec<EditOp> {
        let doc = self.editor.doc();
        let scope = self.editor.scope().clone();
        let graph = self.shared.graph.borrow();
        ids.iter()
            .map(|id| {
                let shown = graph.find(id.as_str()).map(|i| &graph.nodes[i as usize]);
                let mut layout = doc.scope_layout(&scope).and_then(|l| l.nodes.get(id)).cloned().unwrap_or_else(|| NodeLayout {
                    pos: shown.map_or([0.0, 0.0], |n| [n.pos.x, n.pos.y]),
                    width: shown.map(|n| n.width),
                    ..NodeLayout::default()
                });
                change(&mut layout);
                EditOp::SetNodeLayout { scope: scope.clone(), id: id.clone(), layout: Some(layout) }
            })
            .collect()
    }

    fn layout_edit(&mut self, ids: Vec<NodeId>, label: String, change: impl Fn(&mut NodeLayout), cx: &mut Context<Self>) {
        let ops = self.layout_ops(&ids, change);
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// A node resize: the size the drag showed, as one `SetNodeLayout` (height only for a node that
    /// resizes in height). Nothing is committed when the size did not change.
    pub(super) fn finish_node_resize(&mut self, ix: u32, height: bool, cx: &mut Context<Self>) {
        let (id, title, w, h) = {
            let graph = self.shared.graph.borrow();
            let Some(n) = graph.nodes.get(ix as usize) else { return };
            (NodeId::new(n.id.as_ref()), n.title.to_string(), n.width, n.height)
        };
        let doc_layout = self.editor.doc().scope_layout(self.editor.scope()).and_then(|l| l.nodes.get(&id)).cloned();
        let same = doc_layout.as_ref().is_some_and(|l| l.width == Some(w) && (!height || l.height == h));
        if same {
            self.refresh(cx);
            return;
        }
        self.log(format_args!("resized {} to {}x{}", id, w, h.map_or_else(|| "auto".to_owned(), |h| h.to_string())));
        self.layout_edit(vec![id], format!("Resize {title}"), move |l| {
            l.width = Some(w);
            if height {
                l.height = h;
            }
        }, cx);
    }

    /// The cursor over a resize handle, or for the window during a resize drag: both ways for a
    /// frame corner or a node that resizes in height, left and right for width only.
    pub(super) fn resize_cursor(&self) -> Option<(CursorStyle, bool)> {
        use super::gesture::{Gesture, ResizeTarget};
        use super::hit::Handle;
        let both = CursorStyle::ResizeUpLeftDownRight;
        match &self.gesture {
            Gesture::Resize(r) => Some((if matches!(r.target, ResizeTarget::Node { height: false, .. }) { CursorStyle::ResizeLeftRight } else { both }, true)),
            Gesture::Idle => {
                let (ix, handle) = self.hover.resize?;
                let graph = self.shared.graph.borrow();
                let tall = graph.nodes.get(ix as usize).is_none_or(super::rows::resizes_height);
                Some((if handle == Handle::Corner && tall { both } else { CursorStyle::ResizeLeftRight }, false))
            }
            _ => None,
        }
    }

    /// Double-click on a resize handle: the node goes back to its default width and height.
    pub(super) fn reset_size(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some((id, title)) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| (NodeId::new(n.id.as_ref()), n.title.to_string())) else { return };
        let doc_layout = self.editor.doc().scope_layout(self.editor.scope()).and_then(|l| l.nodes.get(&id)).cloned();
        if doc_layout.as_ref().is_some_and(|l| l.width.is_none() && l.height.is_none()) {
            return;
        }
        self.log(format_args!("reset size of {id}"));
        self.layout_edit(vec![id], format!("Reset size of {title}"), |l| {
            l.width = None;
            l.height = None;
        }, cx);
    }

    /// Colour the selected nodes with label colour `label` (none: no colour).
    pub(super) fn set_colour(&mut self, label: Option<u8>, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            return;
        }
        let name = label.and_then(|n| graft_tokens::canvas::LABEL_NAMES.get(usize::from(n) - 1)).copied();
        let label_text = match name {
            Some(c) => format!("Colour {} {c}", self.named(&ids)),
            None => format!("Clear colour of {}", self.named(&ids)),
        };
        let op = EditOp::SetNodeColor { scope: self.editor.scope().clone(), ids, color: colour_token(label) };
        self.transact(Transaction { ops: vec![op], label: Some(label_text), coalesce: None }, cx);
    }

    /// Collapse the selected nodes to their title band, or expand them when all are collapsed.
    pub(super) fn toggle_collapse(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            return;
        }
        let collapse = !self.all_selected(&ids, |n| n.collapsed);
        let label = format!("{} {}", if collapse { "Collapse" } else { "Expand" }, self.named(&ids));
        self.layout_edit(ids, label, |l| l.collapsed = collapse, cx);
    }

    /// Collapse one node to its header, or expand it (its header's chevron).
    pub(super) fn toggle_collapse_node(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some((id, collapsed)) = self.shared.graph.borrow().nodes.get(ix as usize).map(|n| (NodeId::new(n.id.as_ref()), n.collapsed)) else { return };
        if super::project::is_fixed(id.as_str()) {
            return;
        }
        let ids = vec![id];
        let label = format!("{} {}", if collapsed { "Expand" } else { "Collapse" }, self.named(&ids));
        self.layout_edit(ids, label, |l| l.collapsed = !collapsed, cx);
    }

    /// Lock the selected nodes, or unlock them when all are locked.
    pub(super) fn toggle_lock(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            return;
        }
        let lock = !self.all_selected(&ids, |n| n.locked);
        let label = format!("{} {}", if lock { "Lock" } else { "Unlock" }, self.named(&ids));
        match self.editor.set_locked(&ids, lock, label.clone()) {
            Ok(_) => self.log_edit(&label),
            Err(e) => self.notice(format!("{label}: {e}")),
        }
        self.refresh(cx);
    }

    /// Delete the selected nodes, wiring each consumer to the producer of the node's first input
    /// that fits it (the bypass rule), as one step.
    pub(super) fn dissolve(&mut self, cx: &mut Context<Self>) {
        self.delete(true, "Dissolve", cx);
    }

    /// Whether every node in `ids` shown on the canvas satisfies `test`.
    pub(super) fn all_selected(&self, ids: &[NodeId], test: impl Fn(&super::model::CanvasNode) -> bool) -> bool {
        let graph = self.shared.graph.borrow();
        ids.iter().filter_map(|id| graph.find(id.as_str())).all(|i| test(&graph.nodes[i as usize]))
    }

    pub(super) fn set_wire_style(&mut self, style: WireStyle, cx: &mut Context<Self>) {
        self.settings.wire_style = style;
        self.log(format_args!("wire style {}", style.label()));
        self.save_settings();
        self.reindex();
        cx.notify();
    }

    pub(super) fn toggle_minimap(&mut self, cx: &mut Context<Self>) {
        let on = !self.settings.minimap;
        self.log(format_args!("minimap {}", if on { "shown" } else { "hidden" }));
        self.set_minimap_enabled(on, cx);
    }

    pub(super) fn toggle_run_widget(&mut self, cx: &mut Context<Self>) {
        self.set_run_widget_shown(!self.settings.run_widget_shown, cx);
    }

    pub(super) fn toggle_controls(&mut self, cx: &mut Context<Self>) {
        self.set_controls_shown(!self.settings.controls_shown, cx);
    }

    /// The canvas settings now (Preferences > Canvas reads them).
    pub fn canvas_settings(&self) -> settings::CanvasSettings {
        self.settings
    }

    /// Preferences > Canvas: replaces the settings, saves them and redraws (Reset to Defaults passes the defaults).
    /// The settings hold from now on; the answer says whether they were kept for the next start.
    pub fn set_canvas_settings(&mut self, next: settings::CanvasSettings, cx: &mut Context<Self>) -> Result<(), String> {
        self.actions.prompt.set_enabled(next.prompt_complete);
        let mut next = next;
        next.settle();
        self.settings = next;
        let kept = self.keep_settings();
        self.reindex();
        cx.notify();
        kept
    }

    pub(super) fn save_settings(&mut self) {
        // The notice on the canvas says when it did not work.
        let _ = self.keep_settings();
    }

    fn keep_settings(&mut self) -> Result<(), String> {
        let Some(path) = self.options.settings.clone() else { return Ok(()) };
        settings::save(&path, &self.settings).map_err(|e| {
            self.notice(format!("Could not save the canvas settings: {e}"));
            e.to_string()
        })
    }
}

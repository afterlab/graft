//! Node menu commands beyond the clipboard: colour, collapse, lock and dissolve, each one
//! transaction with a history label, plus View › Wire style and View › Minimap (kept in the canvas
//! settings) and the actions that run them from the keymap.

use gpui_kit::*;
use leaxer_graph::{EditOp, NodeLayout, Transaction};
use leaxer_types::{NodeId, TokenName};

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
            .on_action(cx.listener(|this, _: &actions::LockNodes, _, cx| this.toggle_lock(cx)))
            .on_action(cx.listener(|this, _: &actions::CollapseNodes, _, cx| this.toggle_collapse(cx)))
            .on_action(cx.listener(|this, _: &actions::ResetNodeDefaults, _, cx| this.reset_to_defaults(cx)))
            .on_action(cx.listener(|this, _: &actions::DissolveNodes, _, cx| this.dissolve(cx)))
            .on_action(cx.listener(|this, _: &actions::WireStyleSpline, _, cx| this.set_wire_style(WireStyle::Spline, cx)))
            .on_action(cx.listener(|this, _: &actions::WireStyleAngled, _, cx| this.set_wire_style(WireStyle::Angled, cx)))
            .on_action(cx.listener(|this, _: &actions::WireStyleStraight, _, cx| this.set_wire_style(WireStyle::Straight, cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleMinimap, _, cx| this.toggle_minimap(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleSnap, _, cx| this.toggle_snap(cx)))
            .on_action(cx.listener(|this, _: &actions::ToggleGrid, _, cx| this.toggle_grid(cx)))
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

    /// Colour the selected nodes with label colour `label` (none: no colour).
    pub(super) fn set_colour(&mut self, label: Option<u8>, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        if ids.is_empty() {
            return;
        }
        let name = label.and_then(|n| leaxer_tokens::canvas::LABEL_NAMES.get(usize::from(n) - 1)).copied();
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
        self.settings.minimap = !self.settings.minimap;
        self.log(format_args!("minimap {}", if self.settings.minimap { "shown" } else { "hidden" }));
        self.save_settings();
        cx.notify();
    }

    pub(super) fn save_settings(&mut self) {
        let Some(path) = self.options.settings.clone() else { return };
        if let Err(e) = settings::save(&path, &self.settings) {
            self.notice(format!("Could not save the canvas settings: {e}"));
        }
    }
}

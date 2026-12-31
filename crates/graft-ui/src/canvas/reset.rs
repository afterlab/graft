//! Reset to defaults: every constant input of the selected nodes back to its manifest default in
//! one undoable transaction (links, titles, colours and locks are not touched), or one input from
//! its widget's right-click menu or the button at the end of its row. An input at its default shows no
//! affordance; a changed one shows the marker the card and the painted rows draw. A Sampler's menu also has
//! "Use the Model's Settings": the steps, CFG, sampler and scheduler that fit the model wired into it, over values typed
//! by hand too (`graft_graph::fitting`).

use gpui_kit::*;
use graft_graph::{EditOp, Transaction};
use graft_types::{InPortRef, NodeId, PortName};

use super::controls::Key;
use super::geometry;
use super::hit::Hit;
use super::project::is_fixed;
use super::viewport::Lod;
use super::view::CanvasView;
use super::labels;

impl CanvasView {
    /// The input whose label is under a window point (full or compact level of detail).
    pub(super) fn label_at(&self, at: Point<Pixels>, canvas: Bounds<Pixels>) -> Option<Key> {
        if Lod::for_zoom(self.viewport.zoom) == Lod::Silhouette {
            return None;
        }
        let graph = self.shared.graph.borrow();
        let p = self.viewport.to_graph(at, canvas);
        let ix = match self.hit_at(at, canvas) {
            Hit::Node(ix) => ix,
            _ => return None,
        };
        let n = &graph.nodes[ix as usize];
        let i = (0..n.inputs.len()).find(|i| geometry::input_visible(n, *i) && geometry::label_rect(n, *i).contains(&p))?;
        Some((ix, i as u16))
    }

    /// Whether the input still differs from its default (so Reset is offered).
    pub(super) fn input_changed(&self, key: Key) -> bool {
        self.shared.graph.borrow().nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)).is_some_and(|r| r.changed)
    }

    /// The reset ops of node `ix`: one per changed, unlinked input.
    pub(super) fn reset_ops(&self, ix: u32) -> Vec<EditOp> {
        let count = self.shared.graph.borrow().nodes.get(ix as usize).filter(|n| !is_fixed(&n.id)).map_or(0, |n| n.inputs.len());
        (0..count).flat_map(|i| self.reset_ops_for((ix, i as u16))).collect()
    }

    /// Reset one input to its default.
    pub(super) fn reset_input(&mut self, key: Key, cx: &mut Context<Self>) {
        let ops = self.reset_ops_for(key);
        if ops.is_empty() {
            return;
        }
        let label = {
            let graph = self.shared.graph.borrow();
            let n = &graph.nodes[key.0 as usize];
            format!("Reset {} · {}", n.title, n.inputs[key.1 as usize].port.label)
        };
        self.log(format_args!("reset input {label}"));
        self.end_coalescing();
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    fn reset_ops_for(&self, key: Key) -> Vec<EditOp> {
        let graph = self.shared.graph.borrow();
        let Some(node) = graph.nodes.get(key.0 as usize) else { return Vec::new() };
        let Some(row) = node.inputs.get(key.1 as usize).filter(|r| r.changed && !r.linked) else { return Vec::new() };
        let to = InPortRef { node: NodeId::new(node.id.as_ref()), port: PortName::new(row.port.name.as_ref()) };
        let scope = self.editor.scope().clone();
        // A part keeps its place in the list, empty.
        match row.port.edit {
            super::model::RowEdit::Part { .. } => vec![EditOp::SetInput { scope, to, value: serde_json::Value::Null }],
            _ => vec![EditOp::ResetInput { scope, to }],
        }
    }

    /// Reset to Defaults for every selected node: one transaction, one undo step.
    pub(super) fn reset_to_defaults(&mut self, cx: &mut Context<Self>) {
        let ids = self.selected_nodes();
        let indices: Vec<u32> = {
            let graph = self.shared.graph.borrow();
            ids.iter().filter_map(|id| graph.find(id.as_str())).collect()
        };
        let ops: Vec<EditOp> = indices.iter().flat_map(|ix| self.reset_ops(*ix)).collect();
        if ops.is_empty() {
            self.notice("Already at defaults");
            return;
        }
        let label = format!("Reset {} to defaults", labels::nodes(&self.shared.graph.borrow(), &ids));
        self.log(format_args!("reset to defaults {label} ({} inputs)", ops.len()));
        self.end_coalescing();
        self.transact(Transaction { ops, label: Some(label), coalesce: None }, cx);
    }

    /// The settings that fit the model wired into node `ix`, when it is a Sampler and its model's family has some.
    pub(super) fn model_settings_of(&self, ix: u32) -> Option<graft_graph::Fitting> {
        let id = NodeId::new(self.shared.graph.borrow().nodes.get(ix as usize)?.id.as_ref());
        self.editor.model_settings(self.editor.scope(), &id)
    }

    /// "Use the Model's Settings": node `ix` takes every fitting value its inputs do not have (linked inputs stay).
    pub(super) fn use_model_settings(&mut self, ix: u32, cx: &mut Context<Self>) {
        let Some(fit) = self.model_settings_of(ix) else { return };
        if fit.ops.is_empty() {
            self.notice("The Sampler has the model's settings already");
            return;
        }
        let v = &fit.values;
        let label = format!("Use the model's settings ({} steps, CFG {}, {}, {})", v.steps, v.cfg, v.sampler, v.scheduler);
        self.log(format_args!("model settings {} {}{} ({} inputs)", fit.node, fit.arch, fit.variant.as_deref().map(|v| format!(" {v}")).unwrap_or_default(), fit.ops.len()));
        self.end_coalescing();
        self.transact(Transaction { ops: fit.ops, label: Some(label), coalesce: None }, cx);
    }
}

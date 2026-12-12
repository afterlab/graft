//! The seed mode control: a seed input is `{mode, value}`; the mode (fixed, random, increment) is
//! chosen from the list the seed row's mode button opens and written as one edit that keeps the value.

use gpui_kit::*;
use graft_graph::{EditOp, Input, Transaction};
use serde_json::json;

use super::controls::Key;
use super::labels;
use super::model::{SeedMode, SEED_MAX};
use super::commit::in_ref;
use super::view::CanvasView;

impl CanvasView {
    /// Sets the mode of the seed on row `key` (one undoable edit; the seed value stays).
    pub(super) fn set_seed_mode(&mut self, key: Key, mode: SeedMode, cx: &mut Context<Self>) {
        let graph = self.shared.graph.borrow();
        let Some(row) = graph.nodes.get(key.0 as usize).and_then(|n| n.inputs.get(key.1 as usize)) else { return };
        if row.seed_mode == mode {
            return;
        }
        let value = row.value.as_f64().clamp(0.0, SEED_MAX as f64) as u64;
        let to = in_ref(&graph, key.0, key.1);
        let label = format!("Seed mode: {} ({})", mode.label(), labels::edit(&graph, &to));
        drop(graph);
        // Keep any other fields the constant carries (an increment's start, for one).
        let mut constant = match self.editor.doc().node(self.editor.scope(), &to.node).and_then(|n| n.inputs.get(&to.port)) {
            Some(Input::Const { value }) if value.is_object() => value.clone(),
            _ => json!({}),
        };
        constant["mode"] = json!(mode.id());
        constant["value"] = json!(value);
        self.log(format_args!("seed mode {}.{} = {}", to.node, to.port, mode.id()));
        self.end_coalescing();
        let tx = Transaction { ops: vec![EditOp::SetInput { scope: self.editor.scope().clone(), to, value: constant }], label: Some(label), coalesce: None };
        self.transact(tx, cx);
    }
}

//! What the output viewer asks of the canvas: reuse a seed (one `SetInput` on the producing node's
//! seed input), feed a painted mask back into the mask input it was opened from, and open the
//! graph a dropped PNG carries as a new workflow.

use gpui_kit::*;
use std::path::Path;

use super::events::InputTarget;
use super::model::{Value, WidgetKind};
use super::view::CanvasView;

impl CanvasView {
    /// "Reuse seed": the first unlinked seed input of `node` (an engine node path) gets `seed`, one edit.
    pub fn reuse_seed(&mut self, node: &str, seed: u64, cx: &mut Context<Self>) {
        // A node inside a group lives in the group's scope: show it, then edit it there.
        let doc = self.editor.doc();
        if let Some((scope, _, _)) = super::runpaths::resolve(&doc, node)
            && &scope != self.editor.scope()
        {
            self.reveal_node(node, cx);
        }
        let id = node.rsplit('/').next().unwrap_or(node);
        let key = {
            let graph = self.shared.graph.borrow();
            let ix = graph.find(id);
            ix.and_then(|ix| graph.nodes[ix as usize].inputs.iter().position(|r| matches!(r.widget, Some(WidgetKind::Seed)) && !r.linked).map(|p| (ix, p as u16)))
        };
        let Some(key) = key else {
            self.notice(format!("{id} has no seed input to set"));
            cx.notify();
            return;
        };
        self.end_coalescing();
        // Seeds are unsigned 53-bit integers (`model::SEED_MAX`).
        self.commit_value(key, Value::Int(seed.min(super::model::SEED_MAX as u64) as i64), false, cx);
    }

    /// A saved mask file becomes the constant of the mask input the painter was opened from.
    pub fn apply_file_input(&mut self, target: &InputTarget, path: &Path, cx: &mut Context<Self>) {
        let Some(key) = self.key_of(target) else { return };
        self.end_coalescing();
        self.commit_value(key, Value::Text(path.to_string_lossy().into_owned().into()), false, cx);
    }
}

//! What the output viewer asks of the canvas: feed a painted mask back into the mask input it was opened from, and open the
//! graph a dropped PNG carries as a new workflow.

use gpui_kit::*;
use std::path::Path;

use super::events::InputTarget;
use super::model::Value;
use super::view::CanvasView;

impl CanvasView {
    /// A saved mask file becomes the constant of the mask input the painter was opened from.
    pub fn apply_file_input(&mut self, target: &InputTarget, path: &Path, cx: &mut Context<Self>) {
        let Some(key) = self.key_of(target) else { return };
        self.end_coalescing();
        self.commit_value(key, Value::Text(path.to_string_lossy().into_owned().into()), false, cx);
    }
}

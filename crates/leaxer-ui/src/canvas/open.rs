//! Opening another document on the canvas: the start screen hands a template or a file to the
//! shell, and the graph panel shows it in place of the current one (same node catalog).

use gpui_kit::*;
use leaxer_graph::GraphDoc;

use super::gesture::Gesture;
use super::view::CanvasView;
use super::viewport::Viewport;
use crate::editor::Editor;

impl CanvasView {
    /// Replace the open document: a fresh session (empty undo history), the root scope, every control
    /// rebuilt from the new document's values, and the view fitted to its content.
    pub fn open_document(&mut self, doc: GraphDoc, cx: &mut Context<Self>) {
        let catalog = self.editor.catalog().clone();
        self.editor = Editor::new(doc, catalog);
        self.gesture = Gesture::Idle;
        self.menu = None;
        self.palette = None;
        self.context = None;
        self.rename = None;
        self.coalesce = None;
        self.refused = None;
        self.views.clear();
        self.viewport = Viewport::default();
        self.refresh(cx);
        // No control of the old document survives: its values must not leak into the new one.
        self.pending_rebind = Some(Box::new(|_| None));
        self.pending_fit = !self.shared.graph.borrow().is_empty();
        cx.notify();
    }
}

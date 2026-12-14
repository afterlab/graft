//! The canvas paste hook (C0-ui, SM21; lane UIQ fills it): Paste asks the clipboard for media (an image)
//! before it looks for Graft nodes.

use gpui_kit::*;

use super::view::CanvasView;

impl CanvasView {
    /// Paste media from the system clipboard at the drop point; `true` when it did, so Paste stops.
    pub(super) fn paste_media(&mut self, _cx: &mut Context<Self>) -> bool {
        false
    }

    /// Whether the clipboard holds media Paste would take (the Paste row's enabled state).
    pub(super) fn clipboard_has_media(_cx: &App) -> bool {
        false
    }
}

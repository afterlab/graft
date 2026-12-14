//! The canvas drop hook (C0-ui, SM21; lane UIQ fills it): files dropped on the window reach the canvas
//! before the outputs panel. A file the canvas takes (an image becomes a Load Image node at the drop
//! point) is removed from the list; the rest go on to the outputs panel.

use gpui_kit::*;
use std::path::PathBuf;

use super::view::CanvasView;

impl CanvasView {
    /// Take the dropped `paths` the canvas handles (at `at`, window coordinates) and return the others.
    pub fn drop_files(&mut self, paths: Vec<PathBuf>, _at: Point<Pixels>, _cx: &mut Context<Self>) -> Vec<PathBuf> {
        paths
    }
}

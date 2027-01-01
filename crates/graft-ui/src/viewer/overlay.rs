//! Extra drawing over the viewer's picture: the frame guides and the scopes. Each overlay is a function in
//! the [`OVERLAYS`] list; it gets the image size and the zoom and pan and returns an element that fills the
//! pane (or `None`). Both are switched on together from the output's menu ([`shown`]), which adds one row
//! over the view to choose them in; switching them off keeps the choices for the next time.

use gpui_kit::*;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use image::RgbaImage;

use super::surface::Xform;

#[allow(dead_code)]
pub struct OverlayCtx {
    /// The image size in pixels.
    pub dims: (u32, u32),
    pub xform: Xform,
    /// The decoded pixels, for the scopes and the readout.
    pub rgba: Arc<RgbaImage>,
    /// The pane's bounds from the last paint, and the pointer in window coordinates.
    pub bounds: Bounds<Pixels>,
    pub hover: Option<Point<Pixels>>,
}

static SHOWN: AtomicBool = AtomicBool::new(false);

/// Held by a test that switches them on, and by one that reads how a picture is shown without them: tests share a process.
#[cfg(test)]
pub static ONE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Whether guides and scopes are switched on, in every viewer pane.
pub fn shown() -> bool {
    SHOWN.load(Ordering::Relaxed)
}

pub fn show(on: bool) {
    SHOWN.store(on, Ordering::Relaxed);
}

pub type Overlay = fn(&OverlayCtx, &mut App) -> Option<AnyElement>;

pub static OVERLAYS: &[Overlay] = &[super::guides::overlay, super::scopes::overlay];

/// Every overlay's element for one image, in order (later ones draw on top).
pub fn collect(ctx: &OverlayCtx, cx: &mut App) -> Vec<AnyElement> {
    OVERLAYS.iter().filter_map(|o| o(ctx, cx)).collect()
}

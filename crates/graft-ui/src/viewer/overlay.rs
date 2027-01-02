//! Extra drawing over the viewer's picture: the frame guides and the scopes. Each overlay is a function in
//! the [`OVERLAYS`] list; it gets the image size and the zoom and pan and returns an element that fills the
//! pane (or `None`). Both are switched on together from the output's menu ([`shown`]), which adds one row
//! over the view to choose them in; switching them off keeps the choices for the next time.

use gpui_kit::*;

use std::cell::Cell;
use std::sync::Arc;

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

thread_local! {
    /// Of the thread that draws. So each test has its own: the row of switches moves what another one is about to press.
    static SHOWN: Cell<bool> = const { Cell::new(false) };
}

/// Held by the tests that choose which scopes there are.
#[cfg(test)]
pub static ONE_TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Whether guides and scopes are switched on, in every viewer pane.
pub fn shown() -> bool {
    SHOWN.get()
}

pub fn show(on: bool) {
    SHOWN.set(on);
}

pub type Overlay = fn(&OverlayCtx, &mut App) -> Option<AnyElement>;

pub static OVERLAYS: &[Overlay] = &[super::guides::overlay, super::scopes::overlay];

/// Every overlay's element for one image, in order (later ones draw on top).
pub fn collect(ctx: &OverlayCtx, cx: &mut App) -> Vec<AnyElement> {
    OVERLAYS.iter().filter_map(|o| o(ctx, cx)).collect()
}

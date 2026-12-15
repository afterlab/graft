//! The viewer overlay hook (C0-ui, SM21): extra drawing over the pixel viewer's image (frame guides,
//! later others). Each overlay is a function in the [`OVERLAYS`] list owned by the lane that fills it;
//! it gets the image size and the zoom and pan and returns an element that fills the pane (or `None`).

use gpui_kit::*;

use super::surface::Xform;

#[allow(dead_code)]
pub struct OverlayCtx {
    /// The image size in pixels.
    pub dims: (u32, u32),
    pub xform: Xform,
}

pub type Overlay = fn(&OverlayCtx, &mut App) -> Option<AnyElement>;

pub static OVERLAYS: &[Overlay] = &[super::guides::overlay];

/// Every overlay's element for one image, in order (later ones draw on top).
pub fn collect(ctx: &OverlayCtx, cx: &mut App) -> Vec<AnyElement> {
    OVERLAYS.iter().filter_map(|o| o(ctx, cx)).collect()
}

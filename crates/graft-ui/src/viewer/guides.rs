//! Frame guides over the viewer image (lane UIQ, package FG). C0-ui left the overlay empty.

use gpui_kit::*;

use super::overlay::OverlayCtx;

pub fn overlay(_ctx: &OverlayCtx, _cx: &mut App) -> Option<AnyElement> {
    None
}

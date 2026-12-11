//! The one adapter from toolkit-free tokens to GPUI values, and the gpui-kit theme bridge.

use gpui_kit::*;
use leaxer_tokens as tk;

pub fn rgba(c: tk::Rgba) -> Rgba {
    Rgba { r: c.r, g: c.g, b: c.b, a: c.a }
}

pub fn color(role: tk::ColorRole) -> Hsla {
    rgba(tk::color(role)).into()
}

/// Write the token values into gpui-kit's global theme (colours, fonts, radii, font size = rem).
/// The app lane fills this in; the window opens with gpui-kit defaults until then.
pub fn apply(cx: &mut App) {
    let _ = cx;
}

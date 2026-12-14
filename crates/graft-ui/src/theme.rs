//! The one adapter from toolkit-free tokens to GPUI values, and the gpui-kit theme bridge.

use gpui_kit::component::scroll::ScrollbarMode;
use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::*;
use graft_tokens as tk;
use std::sync::atomic::{AtomicU32, Ordering};

pub use crate::theme_map::colors;

pub fn rgba(c: tk::Rgba) -> Rgba {
    Rgba { r: c.r, g: c.g, b: c.b, a: c.a }
}

pub fn hsla(c: tk::Rgba) -> Hsla {
    rgba(c).into()
}

pub fn color(role: tk::ColorRole) -> Hsla {
    hsla(tk::color(role))
}

/// The interface scale (1.0 = design size), set from Preferences > Appearance. Chrome sizes, spacing,
/// radii and type go through the helpers below and follow it; the node canvas has its own zoom.
static UI_SCALE: AtomicU32 = AtomicU32::new(0x3f80_0000); // 1.0f32

pub const SCALE_MIN: f32 = 0.75;
pub const SCALE_MAX: f32 = 2.0;

pub fn ui_scale() -> f32 {
    f32::from_bits(UI_SCALE.load(Ordering::Relaxed))
}

pub fn set_ui_scale(scale: f32) {
    UI_SCALE.store(scale.clamp(SCALE_MIN, SCALE_MAX).to_bits(), Ordering::Relaxed);
}

/// A design-px length at the interface scale.
pub fn scaled(design_px: f32) -> Pixels {
    px(design_px * ui_scale())
}

pub fn px_size(s: tk::Size) -> Pixels {
    scaled(tk::size(s))
}

pub fn px_space(s: tk::Space) -> Pixels {
    scaled(tk::space(s))
}

pub fn px_radius(r: tk::Radius) -> Pixels {
    scaled(tk::radius(r))
}

/// A design-px value as rems of the interface size, so it scales with the canvas zoom (the canvas
/// sets the rem to `REM_PX × zoom` around its node cards).
pub fn rem_of(design_px: f32) -> Rems {
    rems(design_px / tk::REM_PX)
}

pub fn rem_size(s: tk::Size) -> Rems {
    rem_of(tk::size(s))
}

pub fn rem_space(s: tk::Space) -> Rems {
    rem_of(tk::space(s))
}

pub fn rem_radius(r: tk::Radius) -> Rems {
    rem_of(tk::radius(r))
}

/// Text size of a type role in screen px at a canvas zoom (painted labels).
pub fn zoomed_font_px(role: tk::TypeRole, zoom: f32) -> Pixels {
    px(tk::font(role).size * zoom)
}

/// Logical width of a window as a plain number (tokens are toolkit-free).
pub fn logical_width(window: &Window) -> f32 {
    f32::from(window.viewport_size().width)
}

/// Type roles as styles: family, size, weight and line height from `graft-tokens`.
pub trait StyledExt: Styled + Sized {
    fn type_role(self, role: tk::TypeRole) -> Self {
        let f = tk::font(role);
        self.font_family(f.family).text_size(scaled(f.size)).font_weight(FontWeight(f32::from(f.weight))).line_height(scaled(f.line_height))
    }

    /// A type role in rems: scales with the canvas zoom inside node cards.
    fn type_role_rem(self, role: tk::TypeRole) -> Self {
        let f = tk::font(role);
        self.font_family(f.family).text_size(rem_of(f.size)).font_weight(FontWeight(f32::from(f.weight))).line_height(rem_of(f.line_height))
    }

    /// Popup elevation (menus, palette); other elevations follow the same recipe.
    fn elevation(self, e: tk::Elevation) -> Self {
        match tk::shadow(e) {
            Some(s) => self.shadow(vec![BoxShadow {
                color: hsla(s.color),
                offset: point(px(0.0), px(s.offset_y)),
                blur_radius: px(s.blur),
                spread_radius: px(0.0),
                inset: false,
            }]),
            None => self,
        }
    }
}

impl<T: Styled + Sized> StyledExt for T {}

/// Write the token values into gpui-kit's global theme: every colour, the fonts, the radii and the
/// font size (which is also the window rem). Dark mode only.
pub fn apply(cx: &mut App) {
    Theme::change(ThemeMode::Dark, None, cx);
    let value = tk::font(tk::TypeRole::Value);
    Theme::update(cx, |theme| {
        theme.colors = colors();
        // Components that read the resolved tokens (the active folder tab, dock tab panels) get the
        // same values: a token the loaded dark theme left at its own colour would otherwise stay
        // (the active workflow tab one shade off the canvas it joins).
        theme.tokens = gpui_kit::component::theme::ThemeTokens::from(&theme.colors);
        theme.font_family = tk::FONT_UI.into();
        theme.mono_font_family = tk::FONT_MONO.into();
        theme.font_size = scaled(tk::REM_PX);
        theme.mono_font_size = scaled(value.size);
        theme.radius = px_radius(tk::Radius::Small);
        theme.radius_lg = px_radius(tk::Radius::Large);
        theme.window_radius = px_radius(tk::Radius::Panel);
        // Keyboard focus is the control's own border turning Accent; there is no second ring.
        theme.focus_ring = false;
        theme.scrollbar_mode = ScrollbarMode::Hover;
    });
}

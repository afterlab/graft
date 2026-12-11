//! The one adapter from toolkit-free tokens to GPUI values, and the gpui-kit theme bridge.

use gpui_kit::component::scroll::ScrollbarMode;
use gpui_kit::component::theme::{Theme, ThemeMode};
use gpui_kit::*;
use leaxer_tokens as tk;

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

pub fn px_size(s: tk::Size) -> Pixels {
    px(tk::size(s))
}

pub fn px_space(s: tk::Space) -> Pixels {
    px(tk::space(s))
}

pub fn px_radius(r: tk::Radius) -> Pixels {
    px(tk::radius(r))
}

/// Logical width of a window as a plain number (tokens are toolkit-free).
pub fn logical_width(window: &Window) -> f32 {
    f32::from(window.viewport_size().width)
}

/// Type roles as styles: family, size, weight and line height from `leaxer-tokens`.
pub trait StyledExt: Styled + Sized {
    fn type_role(self, role: tk::TypeRole) -> Self {
        let f = tk::font(role);
        self.font_family(f.family).text_size(px(f.size)).font_weight(FontWeight(f32::from(f.weight))).line_height(px(f.line_height))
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
        theme.font_family = tk::FONT_UI.into();
        theme.mono_font_family = tk::FONT_MONO.into();
        theme.font_size = px(tk::REM_PX);
        theme.mono_font_size = px(value.size);
        theme.radius = px_radius(tk::Radius::Small);
        theme.radius_lg = px_radius(tk::Radius::Large);
        theme.window_radius = px_radius(tk::Radius::Panel);
        // Keyboard focus is the control's own border turning Accent; there is no second ring.
        theme.focus_ring = false;
        theme.scrollbar_mode = ScrollbarMode::Hover;
    });
}

//! Colours: roles, surface ladder, state recipes, socket palette.

use crate::Rgba;
use graft_types::{ArchId, Type, TypeExpr};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ColorRole {
    Background,
    Canvas,
    SurfaceSunken,
    /// Panels: both sidebars and the bottom panel (also dialogs and cards).
    Surface,
    /// The menu row and the status bar.
    Chrome,
    /// A lit or hovered item on the chrome: the panel buttons of the status bar.
    ChromeLit,
    SurfaceRaised,
    Field,
    Foreground,
    OnAccent,
    Muted,
    Faint,
    Border,
    /// The one line between two neighbouring regions of the window.
    Divider,
    BorderHover,
    BorderActive,
    Accent,
    AccentHover,
    AccentPressed,
    Ok,
    Warn,
    Error,
    ViewerCheckerLight,
    ViewerCheckerDark,
    CanvasBlack,
    CanvasGrey,
    CanvasWhite,
    /// Frame colours and queue tags, 1..=8.
    Label(u8),
}

static HIGH_CONTRAST: AtomicBool = AtomicBool::new(false);

/// Switch the interface colours to the high-contrast set (pure black surfaces, white ink, bright
/// borders and accent). Takes effect for every colour read after the call.
pub fn set_high_contrast(on: bool) {
    HIGH_CONTRAST.store(on, Ordering::Relaxed);
}

pub fn high_contrast() -> bool {
    HIGH_CONTRAST.load(Ordering::Relaxed)
}

pub fn color(role: ColorRole) -> Rgba {
    if high_contrast() {
        if let Some(hex) = high_contrast_hex(role) {
            return Rgba::hex(hex);
        }
    }
    base_color(role)
}

/// The high-contrast replacements; roles not listed keep their normal value. Every ink against every
/// surface here is at least 7:1 (WCAG AAA); borders are 3:1 or more against the surfaces.
fn high_contrast_hex(role: ColorRole) -> Option<u32> {
    use ColorRole::*;
    Some(match role {
        Background | Canvas | SurfaceSunken | CanvasBlack => 0x000000,
        Surface => 0x121212,
        Chrome => 0x262626,
        ChromeLit => 0x595959,
        SurfaceRaised => 0x1a1a1a,
        Field => 0x1f1f1f,
        OnAccent => 0x000000,
        Muted => 0xe6e6e6,
        Faint => 0xc4c4c4,
        Border => 0x9a9a9a,
        Divider => 0xffffff,
        BorderHover => 0xd0d0d0,
        BorderActive => 0xffffff,
        Accent => 0x5cb8ff,
        AccentHover => 0x94d0ff,
        AccentPressed => 0x3d9be6,
        Ok => 0x5cff8a,
        Warn => 0xffc94d,
        Error => 0xff7b73,
        _ => return None,
    })
}

fn base_color(role: ColorRole) -> Rgba {
    use ColorRole::*;
    Rgba::hex(match role {
        Background => 0x111111,
        Canvas => 0x0d0d0d,
        SurfaceSunken => 0x0b0b0b,
        Surface => 0x1a1a1a,
        Chrome => 0x242424,
        ChromeLit => 0x3a3a3a,
        SurfaceRaised => 0x222222,
        Field => 0x2b2b2b,
        Foreground | OnAccent | CanvasWhite => 0xffffff,
        Muted => 0x999999,
        Faint => 0x666666,
        Border => 0x2e2e2e,
        Divider => 0x424242,
        BorderHover => 0x4a4a4a,
        BorderActive => 0x626262,
        Accent => 0x0a78c8,
        AccentHover => 0x3f96d5,
        AccentPressed => 0x0863a6,
        Ok => 0x3fbf6b,
        Warn => 0xe6a23c,
        Error => 0xec6a63,
        ViewerCheckerLight => 0x3a3a3a,
        ViewerCheckerDark => 0x2a2a2a,
        CanvasBlack => 0x000000,
        CanvasGrey => 0x808080,
        Label(n) => LABELS[(n.clamp(1, 8) - 1) as usize],
    })
}

const LABELS: [u32; 8] = [
    0xd97c7c, 0xd9a66c, 0xc9c76b, 0x83bd84, 0x68baba, 0x799ed2, 0xaa8acc, 0xce89b4,
];

/// Darkest first. Hover = one step up, pressed = one step down.
pub(crate) const SURFACE_LADDER: [ColorRole; 4] = [
    ColorRole::Background,
    ColorRole::Surface,
    ColorRole::SurfaceRaised,
    ColorRole::Field,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
    Normal,
    Hover,
    Pressed,
    Selected,
    Disabled,
    Focused,
}

/// State recipe on the surface ladder.
pub fn surface(level: usize, state: State) -> Rgba {
    let top = SURFACE_LADDER.len() - 1;
    let level = level.min(top);
    let role = match state {
        State::Hover => SURFACE_LADDER[(level + 1).min(top)],
        State::Pressed => SURFACE_LADDER[level.saturating_sub(1)],
        _ => SURFACE_LADDER[level],
    };
    let c = color(role);
    if state == State::Disabled {
        c.with_alpha(DISABLED_OPACITY)
    } else {
        c
    }
}

/// The fill under the pointer on a menu bar name or a menu row (`open`: the menu bar name whose menu is open,
/// one step brighter still). The top of the surface ladder is too close to the menu's own fill to see.
pub fn menu_highlight(open: bool) -> Rgba {
    color(ColorRole::Field).mix(color(ColorRole::Foreground), if open { 0.14 } else { 0.09 })
}

/// The second line, the detail and the shortcut of a row: `Muted`, lighter on the row that has [`menu_highlight`].
pub fn row_detail(lit: bool) -> Rgba {
    let muted = color(ColorRole::Muted);
    if lit {
        muted.mix(color(ColorRole::Foreground), 0.3)
    } else {
        muted
    }
}

/// Accent wash over a surface for selected rows and node headers.
pub fn selection_wash() -> Rgba {
    color(ColorRole::Accent).with_alpha(SELECTION_WASH_OPACITY)
}

/// Hover recipe for a coloured fill (accent, status): 12 % towards white.
pub fn hover_of(resting: Rgba) -> Rgba {
    resting.mix(color(ColorRole::CanvasWhite), 0.12)
}

/// Pressed recipe for a coloured fill: 15 % towards black.
pub fn pressed_of(resting: Rgba) -> Rgba {
    resting.mix(color(ColorRole::CanvasBlack), 0.15)
}

pub(crate) const DISABLED_OPACITY: f32 = 0.40;
pub(crate) const SELECTION_WASH_OPACITY: f32 = 0.24;
pub const MARQUEE_FILL_OPACITY: f32 = 0.15;
pub const DIM_OPACITY: f32 = 0.60;
/// A chip's outline ("SDXL", "v-pred").
pub const CHIP_OUTLINE_OPACITY: f32 = 0.50;
/// The scrim behind a dialog.
pub const SCRIM_OPACITY: f32 = 0.45;
/// The theme overlay (popover backdrops).
pub const OVERLAY_OPACITY: f32 = 0.60;
/// Selected text.
pub const TEXT_SELECTION_OPACITY: f32 = 0.35;
/// A scrollbar thumb.
pub const SCROLLBAR_THUMB_OPACITY: f32 = 0.70;
pub const UNCONNECTED_OPTIONAL_OPACITY: f32 = 0.40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SocketRole {
    Model,
    Clip,
    Vae,
    Conditioning,
    Latent,
    Image,
    Mask,
    Int,
    Seed,
    Float,
    String,
    Bool,
    Opaque,
    File,
    ModelFile,
    Audio,
    Video,
}

/// Colour is never the only carrier: shape and tooltip carry the type too.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SocketShape {
    Circle,
    /// Seeds.
    NotchedCircle,
    /// Opaque and file values.
    Square,
    /// `List<T>`: hollow ring with an inner dot, in T's colour.
    Ring,
}

/// Hues follow the associations node-graph users already know (model violet, CLIP gold, VAE rose,
/// conditioning orange, latent magenta, image blue, mask green).
pub fn socket(role: SocketRole) -> Rgba {
    use SocketRole::*;
    Rgba::hex(match role {
        Model => 0xc87af0,
        Clip => 0xf0c93c,
        Vae => 0xe0567b,
        Conditioning => 0xf2713c,
        Latent => 0xe05ad2,
        Image => 0x5a7cf0,
        Mask => 0x4cd964,
        Int | Seed => 0x4ac8d4,
        Float => 0x8fd44a,
        String => 0xb4e3ab,
        Bool => 0xc7dc3c,
        Opaque => 0x8fc0e3,
        File => 0xc9c9c9,
        ModelFile => 0xf5e3a1,
        Audio => 0x7c5cff,
        Video => 0x2fc8a0,
    })
}

pub fn socket_for(ty: &Type) -> (SocketRole, SocketShape) {
    use SocketRole as S;
    use SocketShape::*;
    match ty {
        Type::List(inner) => (socket_for(inner).0, Ring),
        Type::Model(_) => (S::Model, Circle),
        Type::Clip(_) => (S::Clip, Circle),
        Type::Vae(_) => (S::Vae, Circle),
        Type::Conditioning(_) => (S::Conditioning, Circle),
        Type::Latent(_) => (S::Latent, Circle),
        Type::Image => (S::Image, Circle),
        Type::Mask => (S::Mask, Circle),
        Type::Int => (S::Int, Circle),
        Type::Seed => (S::Seed, NotchedCircle),
        Type::Float => (S::Float, Circle),
        Type::String => (S::String, Circle),
        Type::Bool => (S::Bool, Circle),
        Type::Opaque(_) => (S::Opaque, Square),
        // File sockets keep the square shape; media files take the media hue.
        Type::File(m) => {
            let mime = m.to_string();
            let role = if mime.starts_with("video/") {
                S::Video
            } else if mime.starts_with("audio/") {
                S::Audio
            } else {
                S::File
            };
            (role, Square)
        }
        Type::ModelFile(_) => (S::ModelFile, Circle),
        Type::ModelDir(_) => (S::ModelFile, Square),
        Type::Audio => (S::Audio, Circle),
        Type::Video => (S::Video, Circle),
    }
}

/// The same for a port whose type a node leaves open: `Model<A>` is a model of any architecture.
pub fn socket_for_expr(expr: &TypeExpr) -> (SocketRole, SocketShape) {
    match expr {
        TypeExpr::Concrete(t) => socket_for(t),
        TypeExpr::ArchVar { ctor, .. } => socket_for(&ctor.apply(ArchId::new("any"))),
        TypeExpr::List(e) => (socket_for_expr(e).0, SocketShape::Ring),
        TypeExpr::Var(_) => (SocketRole::Opaque, SocketShape::Circle),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// WCAG contrast of two opaque colours.
    fn contrast(a: Rgba, b: Rgba) -> f32 {
        let light = |c: Rgba| {
            let part = |v: f32| {
                if v <= 0.03928 {
                    v / 12.92
                } else {
                    ((v + 0.055) / 1.055).powf(2.4)
                }
            };
            0.2126 * part(c.r) + 0.7152 * part(c.g) + 0.0722 * part(c.b) + 0.05
        };
        let (a, b) = (light(a), light(b));
        a.max(b) / a.min(b)
    }

    #[test]
    fn text_can_be_read_on_every_surface() {
        for high in [false, true] {
            set_high_contrast(high);
            for surface in SURFACE_LADDER {
                for ink in [
                    ColorRole::Foreground,
                    ColorRole::Muted,
                    ColorRole::Warn,
                    ColorRole::Error,
                ] {
                    let is = contrast(color(ink), color(surface));
                    assert!(is >= 4.5, "{ink:?} on {surface:?}: {is:.2}");
                }
            }
            let is = contrast(row_detail(true), menu_highlight(false));
            assert!(is >= 4.5, "the detail of the chosen row: {is:.2}");
        }
        set_high_contrast(false);
    }
}

//! Node-canvas tokens: grid, wires, frames, level-of-detail text, node controls and the frame-time
//! overlay. Values are design px (graph units at zoom 1) unless a comment says screen px.

use crate::{ColorRole, Rgba, color};

/// A major grid line every this many grid cells (`Size::NodeGrid`).
pub const GRID_MAJOR_EVERY: u32 = 8;
/// Minor grid lines are hidden when they would be closer than this on screen (screen px).
pub const GRID_MINOR_MIN_SPACING: f32 = 10.0;

pub fn grid_minor() -> Rgba {
    color(ColorRole::Border).with_alpha(0.35)
}

pub fn grid_major() -> Rgba {
    color(ColorRole::Border).with_alpha(0.80)
}

/// Bézier handle length as a share of the horizontal distance between the two ends …
pub const WIRE_HANDLE_RATIO: f32 = 0.5;
/// … but never shorter than this, so short and backwards wires still leave their socket sideways.
pub const WIRE_HANDLE_MIN: f32 = 40.0;
/// Points sampled per curved wire piece for hover hit-testing.
pub const WIRE_HIT_SAMPLES: usize = 24;
/// Angled wires: corner radius, and the straight stub out of and into a socket before a wire that
/// runs backwards turns.
pub const WIRE_CORNER_RADIUS: f32 = 12.0;
pub const WIRE_STUB: f32 = 24.0;
/// Below the compact level of detail wires are simplified (splines straight, angled corners sharp)
/// and drawn over the node silhouettes at this opacity, so each one reads port to port.
pub const FAR_WIRE_OPACITY: f32 = 0.55;

/// A node colour (`label1`..`label8`) tints the title band by this share of the label colour and
/// the body by this one.
pub const NODE_TINT_TITLE: f32 = 0.42;
pub const NODE_TINT_BODY: f32 = 0.07;
/// Menu names of the node colours `label1`..`label8`.
pub const LABEL_NAMES: [&str; 8] = ["Red", "Orange", "Yellow", "Green", "Teal", "Blue", "Purple", "Pink"];

/// Minimap (`Size::MinimapWidth` × `Size::MinimapHeight`, bottom-right of the canvas): backdrop
/// opacity over `SurfaceSunken`, uncoloured node blocks (`Muted`), frame fills (their label
/// colour) and the viewport rectangle's fill (`Accent`).
pub const MINIMAP_OPACITY: f32 = 0.92;
pub const MINIMAP_NODE_OPACITY: f32 = 0.55;
pub const MINIMAP_FRAME_OPACITY: f32 = 0.22;
pub const MINIMAP_VIEW_FILL_OPACITY: f32 = 0.10;

pub const FRAME_FILL_OPACITY: f32 = 0.07;
pub const FRAME_BORDER_OPACITY: f32 = 0.45;

/// Painted labels smaller than this on screen are skipped (screen px).
pub const MIN_TEXT_PX: f32 = 3.0;
/// Frame titles never shrink below this on screen, so groups stay readable zoomed out (screen px).
pub const FRAME_TITLE_MIN_PX: f32 = 11.0;

/// Margin around the content when fitting the view (screen px).
pub const FIT_MARGIN: f32 = 48.0;

/// Frame-time overlay backdrop opacity over `SurfaceSunken`.
pub const OVERLAY_OPACITY: f32 = 0.88;
/// Frames averaged by the overlay.
pub const FRAME_STATS_WINDOW: usize = 120;

/// Automatic pan used to read the overlay while the view moves (screen px per second).
pub const AUTO_PAN_SPEED: f32 = 900.0;

/// Rows the add-node palette lists at once (the highlighted one stays in view).
pub const PALETTE_ROWS: usize = 10;

/// Transactions the canvas history list shows (the newest; the session keeps more).
pub const HISTORY_ROWS: usize = 24;

/// Widget entities kept for nodes that scrolled out of view before the least recently used go.
pub const WIDGET_CACHE_MAX: usize = 400;

/// Node title band fill and card body fill on the surface ladder.
pub const NODE_TITLE_ROLE: ColorRole = ColorRole::SurfaceRaised;
pub const NODE_BODY_ROLE: ColorRole = ColorRole::Surface;

/// Share of a node row given to the input's label at full and compact level of detail. At the
/// default card width this leaves a seed field room for all 16 digits of the largest seed.
pub const LABEL_SHARE: f32 = 0.30;

/// Digits of the largest seed (2^53 - 1 = 9007199254740991): a card with a seed field is never so
/// narrow that they do not all show.
pub const SEED_DIGITS: usize = 16;
/// Advance of one Geist Mono glyph (every glyph, digits included) as a share of the font size.
pub const MONO_ADVANCE: f32 = 0.6;

/// Socket shapes, each a share of the socket dot's diameter (`Size::NodeSocketDot`, hovered or not).
pub mod socket {
    /// Corner radius of a square socket (opaque and file types).
    pub const SQUARE_RADIUS: f32 = 1.0 / 6.0;
    /// Stroke of a ring socket …
    pub const RING_STROKE: f32 = 0.2;
    /// … and the filled core inside it.
    pub const RING_CORE: f32 = 0.36;
    /// Width and depth of the notch cut into the top of a notched circle (seeds).
    pub const NOTCH_WIDTH: f32 = 0.28;
    pub const NOTCH_DEPTH: f32 = 0.42;
}

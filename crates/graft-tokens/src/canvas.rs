//! Node-canvas tokens: grid, wires, frames, level-of-detail text, node controls and the frame-time
//! overlay. Values are design px (graph units at zoom 1) unless a comment says screen px.

use crate::{ColorRole, Rgba};

/// The grid is one dot per `Size::NodeGrid` cell, the lattice frames, node origins and node sizes snap to.
/// Dots closer than this on screen skip to every second cell, then every fourth, … (screen px).
pub const GRID_MINOR_MIN_SPACING: f32 = 12.0;

/// A dot at full strength: its ink (opaque over `ColorRole::Canvas`) and its side (screen px, whole device
/// pixels).
pub const GRID_DOT_INK: Rgba = Rgba::hex(0x505050);
pub const GRID_DOT: f32 = 1.0;
/// The dots fade like a vignette fixed to the canvas viewport: full strength inside this share of the
/// viewport's half-width and half-height (an ellipse with the viewport's aspect), fading smoothly to
/// nothing at the outer share. Only the dots fade; the background stays flat.
pub const GRID_VIGNETTE_INNER: f32 = 0.3;
pub const GRID_VIGNETTE_OUTER: f32 = 0.88;

/// Height of one column of the synthetic fixture layout and radius of the dev auto-pan circle (graph units).
pub const LAYOUT_COLUMN_SPAN: f32 = 2176.0;
/// The dots fade out between these zooms (invisible at the first, full strength at the second).
pub(crate) const GRID_FADE_FROM: f32 = 0.18;
pub(crate) const GRID_FADE_TO: f32 = 0.45;

pub fn grid_fade(zoom: f32) -> f32 {
    ((zoom - GRID_FADE_FROM) / (GRID_FADE_TO - GRID_FADE_FROM)).clamp(0.0, 1.0)
}

/// The vignette's strength (0 to 1) at a point `u`, `v` of the viewport, each in half-extents from its
/// centre (-1 to 1 at the edges).
pub fn grid_vignette(u: f32, v: f32) -> f32 {
    let t = ((u.hypot(v) - GRID_VIGNETTE_INNER) / (GRID_VIGNETTE_OUTER - GRID_VIGNETTE_INNER))
        .clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Node cards and frames: the corner radius (of the outer edge; the inner curve is the radius less the
/// border) and border width (graph units, so both scale with the zoom), the border ink at rest and hovered,
/// and the card fill. A subtle 1 px border and an 8 px corner; selection draws an Accent border over it.
pub const NODE_RADIUS: f32 = 8.0;
pub const NODE_BORDER: f32 = 1.0;
pub const NODE_BORDER_INK: Rgba = Rgba::hex(0x333333);
pub const NODE_BORDER_HOVER: Rgba = Rgba::hex(0x4a4a4a);
pub const NODE_FILL: Rgba = Rgba::hex(0x1a1a1a);
/// Fields, selects and plots inside a node card: their corner radius (graph units).
pub const NODE_CONTROL_RADIUS: f32 = 6.0;
/// How strongly the row of a subgraph card that the keyboard acts on is lit (the foreground colour over it).
pub const LIT_ROW_ALPHA: f32 = 0.08;
/// Space between the header's hairline and the first row of the body (graph units).
pub const NODE_BODY_PAD: f32 = 4.0;
/// The hairline between a card's header and its body.
pub const NODE_RULE_ROLE: ColorRole = ColorRole::Border;
/// The small asterisk after the label of a required input.
pub const NODE_REQUIRED_ROLE: ColorRole = ColorRole::Accent;
pub const NODE_REQUIRED_MARK: &str = "*";
/// The mark's type role: semibold, so it reads apart from the round changed-from-default dot.
pub const NODE_REQUIRED_TYPE: crate::TypeRole = crate::TypeRole::NodeTitle;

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
/// A bypassed node's title band mixes this label colour (Purple) in by this share; a muted node is dimmed instead.
pub const BYPASS_LABEL: u8 = 7;
pub const BYPASS_TINT: f32 = 0.55;
/// Menu names of the node colours `label1`..`label8`.
pub const LABEL_NAMES: [&str; 8] = [
    "Red", "Orange", "Yellow", "Green", "Teal", "Blue", "Purple", "Pink",
];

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

/// Width of a named-wire card (Set, Get) as a share of the node card width.
pub const NAMED_WIDTH_SHARE: f32 = 0.6;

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

/// Node title band fill on the surface ladder (the body is `NODE_FILL`).
pub const NODE_TITLE_ROLE: ColorRole = ColorRole::Surface;

/// Type roles of node text: the title (semibold), the muted category at the title's right, row labels
/// and the painted values.
pub const NODE_TITLE_TYPE: crate::TypeRole = crate::TypeRole::NodeTitle;
pub const NODE_CATEGORY_TYPE: crate::TypeRole = crate::TypeRole::UiSmall;
pub const NODE_LABEL_TYPE: crate::TypeRole = crate::TypeRole::NodeLabel;

/// The header's category always gets at least this share of the header; it takes whatever more the
/// title leaves free, and a path that still does not fit drops whole leading segments.
pub const CATEGORY_SHARE: f32 = 0.4;

/// A prompt field is this many text lines tall at least and at most; it grows with its text in
/// between (a longer text scrolls inside the field).
pub const PROMPT_MIN_LINES: usize = 3;
pub const PROMPT_MAX_LINES: usize = 8;
/// Average advance of a proportional-font glyph as a share of the font size, used to estimate how
/// many lines a prompt wraps to (geometry never reads layout back).
pub const PROSE_ADVANCE: f32 = 0.54;
/// The same estimate for menu rows, which sizes a menu to its widest row: medium-weight labels and
/// shortcut text with capitals and "+" run wider than prose, and a cut label is worse than spare room.
pub const MENU_ADVANCE: f32 = 0.6;
/// Rows of a node the curve plot is divided into on each axis (grid lines).
pub const CURVE_GRID: usize = 4;
/// Samples of a drawn curve.
pub const CURVE_SAMPLES: usize = 48;
/// Grab radius of a curve point (graph units).
pub const CURVE_GRAB: f32 = 8.0;

/// Prompt weight highlighting: a weight above 1 is drawn in the accent colour, below 1 muted.
pub const WEIGHT_UP: crate::ColorRole = crate::ColorRole::Accent;
pub const WEIGHT_DOWN: crate::ColorRole = crate::ColorRole::Muted;

/// Digits of the largest seed (2^53 - 1 = 9007199254740991): a card with a seed field is never so
/// narrow that they do not all show.
pub const SEED_DIGITS: usize = 16;
/// Advance of one Geist Mono glyph (every glyph, digits included) as a share of the font size.
pub const MONO_ADVANCE: f32 = 0.6;

/// A canvas narrower than this (logical px) collapses the minimap, so it never covers node content.
pub const MINIMAP_MIN_CANVAS: f32 = 1000.0;

/// Socket shapes, each a share of the socket dot's diameter (`Size::NodeSocketDot`, hovered or not).
pub mod socket {
    /// A hovered socket, or the one a dragged wire would connect to: a soft halo of its own colour
    /// (diameter as a share of the dot, opacity), and a dark ring of the card fill around every dot so
    /// it reads against the card edge (stroke as a share of the dot).
    pub const HALO: f32 = 1.9;
    pub const HALO_ALPHA: f32 = 0.28;
    pub const EDGE_STROKE: f32 = 0.16;
    /// Corner radius of a square socket (opaque and file types).
    pub const SQUARE_RADIUS: f32 = 1.0 / 6.0;
    /// Stroke of a ring socket …
    pub const RING_STROKE: f32 = 0.2;
    /// … and the filled core inside it.
    pub const RING_CORE: f32 = 0.36;
    /// Width and depth of the notch cut into the top of a notched circle (seeds).
    pub const NOTCH_WIDTH: f32 = 0.28;
    pub const NOTCH_DEPTH: f32 = 0.42;
    /// A required input with no value or link: a calm Error ring around its socket (diameter and
    /// stroke as shares of the dot, then its opacity). No band, no border: the hover card explains.
    pub const MISSING_RING: f32 = 1.75;
    pub const MISSING_STROKE: f32 = 0.18;
    pub const MISSING_ALPHA: f32 = 0.7;
    /// A Run refused for that input: the ring swells `MISSING_PULSE_COUNT` times over
    /// `activity::MISSING_PULSE`, up to `MISSING_PULSE_GROWTH` times its size, fading as it grows.
    pub const MISSING_PULSE_COUNT: f32 = 3.0;
    pub const MISSING_PULSE_GROWTH: f32 = 2.4;
}

/// The floating Run widget (screen px): a card with the node cards' radius and a drop shadow. Left to right (top to
/// bottom on the left and right edges): the Run button, a divider, minus, the typed count, plus and the more button.
/// `THICKNESS` is its size across, which is also the height of the zoom controls box under the minimap.
pub mod run_pill {
    pub const THICKNESS: f32 = 44.0;
    /// Space around the items.
    pub const PAD: f32 = 4.0;
    /// Distance from the canvas edge.
    pub const INSET: f32 = 12.0;
    /// The Run (Stop) button, a square across the whole inner height.
    pub const BUTTON: f32 = 36.0;
    /// Minus, plus and more.
    pub const STEP: f32 = 32.0;
    /// The count field's length along the axis (four digits fit).
    pub const FIELD: f32 = 45.0;
    /// The count field's length along the axis on the left and right edges.
    pub const FIELD_TALL: f32 = 28.0;
    /// Between the step items, and around the divider.
    pub const GAP: f32 = 2.0;
    pub const SEPARATION: f32 = 4.0;
    pub const DIVIDER: f32 = 1.0;
    pub const ICON: f32 = 18.0;
    /// The Run button with no engine attached.
    pub const DISABLED_ALPHA: f32 = 0.4;
    /// The empty places the widget can snap to while it is dragged.
    pub const TARGET_ALPHA: f32 = 0.35;
    /// The most runs one press of Run queues.
    pub const MAX_DIGITS: usize = 4;

    /// The widget's length along its axis (it is as wide as the minimap when laid out flat).
    pub const fn length(vertical: bool) -> f32 {
        let field = if vertical { FIELD_TALL } else { FIELD };
        2.0 * PAD + BUTTON + 2.0 * SEPARATION + DIVIDER + 3.0 * STEP + field + 3.0 * GAP
    }
}

/// Sticky notes: the size a new note gets and the least a resize leaves (graph units), and how far
/// the label colour tints a note's body (its title band uses `NODE_TINT_TITLE`).
pub const NOTE_WIDTH: f32 = 240.0;
pub const NOTE_HEIGHT: f32 = 160.0;
pub const NOTE_MIN_WIDTH: f32 = 120.0;
pub const NOTE_MIN_HEIGHT: f32 = 72.0;
pub const NOTE_TINT_BODY: f32 = 0.22;

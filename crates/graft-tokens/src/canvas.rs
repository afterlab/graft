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

/// A zoom step eases in over this long (none with reduced motion).
pub const ZOOM_EASE: std::time::Duration = std::time::Duration::from_millis(80);
/// How fast the view follows a drag held at the canvas edge, at its fastest (screen px a second).
pub const EDGE_PAN_SPEED: f32 = 900.0;
/// How far an arrow key moves the view with nothing selected, as a share of the canvas.
pub const PAN_STEP: f32 = 0.1;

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

/// The height that is kept free for the node an asset goes through into a list of references.
pub const LINK_ROOM: f32 = 260.0;

/// The minimap card (screen px): the map over its bar in one card like the Run widget's (`run_pill` has the bar).
pub mod minimap {
    use std::time::Duration;

    /// The card's width and the map's height: at first, the least and the most a drag of its corner gives.
    pub const SIZE: [f32; 2] = [240.0, 140.0];
    pub const MIN: [f32; 2] = [200.0, 112.0];
    pub const MAX: [f32; 2] = [360.0, 240.0];
    /// How far Shift and an arrow resize it.
    pub const SIZE_STEP: f32 = 20.0;
    /// A canvas narrower than this shows the bar alone, and so does one less than `FOLD_HEIGHT` cards high.
    pub const MIN_CANVAS: f32 = 1000.0;
    pub const FOLD_HEIGHT: f32 = 2.0;
    /// In a canvas lower than this the bar is its first button where it would push the Run widget up.
    pub const LOW: f32 = 400.0;
    /// The most of the canvas' width a card takes.
    pub const SHARE: f32 = 0.36;

    /// The bar's buttons, as high as those of the Run row, and the percentage; in a card narrower than `NARROW` they
    /// are closer.
    pub const BUTTON: [f32; 2] = [32.0, 36.0];
    pub const PERCENT: f32 = 56.0;
    pub const NARROW: f32 = 236.0;
    pub const BUTTON_NARROW: f32 = 28.0;
    pub const PERCENT_NARROW: f32 = 46.0;
    pub const GAP_NARROW: f32 = 1.0;
    /// The part of the corner that resizes the card, and the lines that show it.
    pub const GRIP: f32 = 14.0;
    pub const GRIP_LINE: f32 = 6.0;

    /// Between the content and the map's edge; the largest scale, so that a small workflow stays small.
    pub const PAD: f32 = 10.0;
    pub const SCALE_MAX: f32 = 0.12;
    /// The most of an empty stretch between the nodes (graph units) the map shows: of what is further apart, the rest is
    /// left out, so that two groups of nodes far from each other stay large enough to read.
    pub const FOLD: f32 = 600.0;
    /// Wires are drawn up to so many nodes; past `SINGLE_NODES` the blocks of one colour are one shape.
    pub const WIRE_NODES: usize = 200;
    pub const SINGLE_NODES: usize = 800;
    /// The least side of a block, its corners when it is wide enough, and the stripe of what the node makes with the
    /// least size of a block that has one.
    pub const BLOCK_MIN: f32 = 1.5;
    pub const BLOCK_RADIUS: f32 = 1.5;
    pub const STRIPE: f32 = 2.5;
    pub const STRIPE_FROM: [f32; 2] = [8.0, 7.0];
    /// The outline of a waiting block; the ring of a running or selected one and its distance from the block.
    pub const THIN: f32 = 0.75;
    pub const RING: f32 = 1.5;
    pub const RING_GAP: f32 = 0.5;
    /// The mark of a failed node: the disc and the arm of its cross.
    pub const MARK: f32 = 11.0;
    pub const MARK_ARM: f32 = 2.0;
    /// The frame around what the canvas shows: its least size, its line (thicker while it is dragged) and corners.
    pub const VIEW_MIN: [f32; 2] = [12.0, 9.0];
    pub const VIEW_LINE: f32 = 1.25;
    pub const VIEW_LINE_HELD: f32 = 2.0;
    pub const VIEW_RADIUS: f32 = 2.5;
    pub const VIEW_ALPHA: f32 = 0.8;
    /// How much is dimmed outside it: less where the blocks are small.
    pub const DIM: f32 = 0.36;
    pub const DIM_MANY: f32 = 0.2;

    /// How much of its colour a block has over the map's fill: at rest, waiting, finished, from the cache, the part of
    /// a running one that is still to do; frames and their outline; wires.
    pub const REST: f32 = 0.57;
    pub const DONE: f32 = 0.66;
    pub const CACHED: f32 = 0.57;
    pub const TO_DO: f32 = 0.45;
    pub const FRAME_FILL: f32 = 0.16;
    pub const FRAME_LINE: f32 = 0.5;
    pub const WIRE: f32 = 0.28;
    /// With high contrast a finished block and one from the cache keep their full colour, and a wire this much.
    pub const WIRE_CLEAR: f32 = 0.6;

    /// A jump of the view takes this long.
    pub const JUMP: Duration = Duration::from_millis(140);
}

/// The least of the content (screen px) that stays in view when the canvas or the minimap is dragged.
pub const KEEP_IN_VIEW: f32 = 48.0;

pub const FRAME_FILL_OPACITY: f32 = 0.07;
pub const FRAME_BORDER_OPACITY: f32 = 0.45;

/// Painted labels smaller than this on screen are skipped (screen px).
pub const MIN_TEXT_PX: f32 = 3.0;
/// Frame titles never shrink below this on screen, so groups stay readable zoomed out (screen px).
pub const FRAME_TITLE_MIN_PX: f32 = 11.0;
/// The title on a node too far out to show more: its size on screen, and the narrowest card that still has one.
pub const SILHOUETTE_TITLE_PX: f32 = 10.5;
pub const SILHOUETTE_TITLE_MIN_WIDTH: f32 = 40.0;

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

/// The picture of an Asset node: its height for its width, how dark the plate of its label is, and the height of the box
/// that says that the asset is not on this PC.
pub const ASSET_PICTURE_ASPECT: f32 = 0.75;
pub const ASSET_PLATE: f32 = 0.9;
pub const ASSET_LOST_HEIGHT: f32 = 150.0;

/// A chip under a prompt: its height, its small picture, and the words of the buttons under it.
pub const CHIP_HEIGHT: f32 = 36.0;
pub const CHIP_PICTURE: f32 = 28.0;
/// A picture of "What the model gets", and how high its text gets before it scrolls.
pub const SENT_PICTURE: f32 = 88.0;
pub const SENT_TEXT_HEIGHT: f32 = 220.0;
pub const CHIP_BORDER: crate::ColorRole = crate::ColorRole::BorderHover;
pub const CHIP_BUTTON_TYPE: crate::TypeRole = crate::TypeRole::UiSmallStrong;

/// The name of an asset in a prompt, and one that something is wrong with (its line is waved too).
pub const NAME_ROLE: crate::ColorRole = crate::ColorRole::Label(6);
pub const NAME_PROBLEM_ROLE: crate::ColorRole = crate::ColorRole::Warn;

/// Digits of the largest seed (2^53 - 1 = 9007199254740991): a card with a seed field is never so
/// narrow that they do not all show.
pub const SEED_DIGITS: usize = 16;
/// Advance of one Geist Mono glyph (every glyph, digits included) as a share of the font size.
pub const MONO_ADVANCE: f32 = 0.6;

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

/// The floating Run widget (screen px): a card with the node cards' radius and a drop shadow, made of the Run row
/// (`LENGTH` long, `ROW` high: Run, minus, the typed count, plus, a divider and the more button) and, beyond it, the
/// deck that says what goes on. On the left and right edges the row is a column (`COLUMN` wide) and the deck stands
/// beside it.
pub mod run_pill {
    use std::time::Duration;

    /// The space around the buttons, and between two.
    pub const PAD: f32 = 4.0;
    pub const GAP: f32 = 2.0;
    /// Distance of the Run widget from the canvas edge.
    pub const INSET: f32 = 12.0;

    /// The card lying flat: its length, and the shorter one without the word on Run in a canvas narrower than
    /// `NARROW`.
    pub const LENGTH: f32 = 300.0;
    pub const LENGTH_SHORT: f32 = 236.0;
    pub const NARROW: f32 = 340.0;
    /// The Run row between the card's hairlines.
    pub const ROW: f32 = 44.0;
    /// The column on the left and right edges: across and along, hairlines included.
    pub const COLUMN: f32 = 46.0;
    pub const COLUMN_LENGTH: f32 = 186.0;
    pub const HAIRLINE: f32 = 1.0;

    /// The Run button: lying flat, without its word, and in the column.
    pub const RUN: f32 = 92.0;
    pub const RUN_SHORT: f32 = 28.0;
    pub const RUN_HEIGHT: f32 = 36.0;
    pub const RUN_TALL: f32 = 52.0;
    pub const RUN_GAP: f32 = 8.0;
    pub const RUN_GAP_TALL: f32 = 3.0;
    pub const RUN_LINE_TALL: f32 = 12.0;
    /// White has no brighter hover: the Run button darkens this far towards the canvas instead.
    pub const RUN_HOVER: f32 = 0.10;
    pub const RUN_PRESSED: f32 = 0.24;
    /// Between Run and what counts.
    pub const APART: f32 = 6.0;
    pub const APART_TALL: f32 = 4.0;

    /// Minus and plus (square; as wide and `STEP_TALL` high in the column), the more button.
    pub const COUNT_STEP: f32 = 36.0;
    pub const STEP_TALL: f32 = 28.0;
    pub const MORE: f32 = 28.0;
    pub const ICON: f32 = 16.0;
    pub const ICON_TALL: f32 = 14.0;
    /// The count field takes the length that is left; its height, and its digits.
    pub const FIELD_HEIGHT: f32 = 28.0;
    pub const FIELD_TALL: f32 = 26.0;
    pub const DIGITS: f32 = 13.0;
    pub const DIVIDER: f32 = 18.0;
    pub const DIVIDER_MARGIN: f32 = 3.0;

    /// The deck with two lines and with one, the bar under it, and the deck beside the column.
    pub const DECK: f32 = 47.0;
    pub const DECK_SHORT: f32 = 33.0;
    pub const BAR: f32 = 3.0;
    pub const DECK_LENGTH: f32 = 290.0;
    pub const BESIDE: f32 = 8.0;
    /// The filled play, pause and stop, the close cross, and the square they are pressed in.
    pub const GLYPH: f32 = 14.0;
    pub const GLYPH_BUTTON: f32 = 28.0;
    pub const GLYPH_SMALL: f32 = 12.0;
    /// A button with a word in the deck: its height is `Size::Control`.
    pub const WORD_PAD: f32 = 10.0;
    pub const WORD_GAP: f32 = 6.0;
    /// The bar that has no share to show: its length and where it rests, as shares of the track.
    pub const SWEEP_LENGTH: f32 = 0.18;
    pub const SWEEP_REST: f32 = 0.30;

    /// The list of run counts: its distance from the card, its cells and its last row.
    pub const LIST_GAP: f32 = 4.0;
    pub const LIST_CELL: f32 = 28.0;
    /// A hint stands this far off the card, centred on its button in a strip this long.
    pub const HINT_GAP: f32 = 6.0;
    pub const HINT_STRIP: f32 = 280.0;

    pub const DISABLED_ALPHA: f32 = 0.4;
    /// The empty places the widget can snap to while it is dragged.
    pub const TARGET_ALPHA: f32 = 0.35;
    /// The digits of the most runs one press of Run queues.
    pub const MAX_DIGITS: usize = 4;

    /// What the engine does reaches the widget at most this often.
    pub const EVERY: Duration = Duration::from_millis(250);
    /// A bar without a share is drawn this often while it sweeps.
    pub const SWEEP: Duration = Duration::from_millis(33);
    /// The times it shows move this often.
    pub const TICK: Duration = Duration::from_millis(1000);
    /// A second press of Run this soon is the same press.
    pub const DOUBLE_PRESS: Duration = Duration::from_millis(400);
    /// Minus or plus held: the time to the second step and between the next ones.
    pub const HOLD_DELAY: Duration = Duration::from_millis(400);
    pub const HOLD_REPEAT: Duration = Duration::from_millis(250);
    /// How long the choice of Stop and the note of added runs stay.
    pub const CHOICE: Duration = Duration::from_millis(6000);
    /// The pointer rests this long on a button without a word before its hint shows.
    pub const HINT_DELAY: Duration = Duration::from_millis(500);
}

/// Sticky notes: the size a new note gets and the least a resize leaves (graph units), and how far
/// the label colour tints a note's body (its title band uses `NODE_TINT_TITLE`).
pub const NOTE_WIDTH: f32 = 240.0;
pub const NOTE_HEIGHT: f32 = 160.0;
pub const NOTE_MIN_WIDTH: f32 = 120.0;
pub const NOTE_MIN_HEIGHT: f32 = 72.0;
pub const NOTE_TINT_BODY: f32 = 0.22;

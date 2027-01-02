//! Node activity tokens: how a node looks while a workflow runs and after it ran. The node
//! executing right now gets an accent outline and a pulsing glow, an in-node progress bar and a step
//! tag; queued, cached, finished, failed, cancelled and skipped nodes each have their own colour,
//! outline and tag.
//! Values are design px (graph units at zoom 1) unless a comment says screen px.

use crate::{ColorRole, TypeRole};
use std::time::Duration;

/// What a node is doing, as far as its look goes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ActivityPhase {
    Queued,
    Running,
    /// Served from the cache: it did not execute.
    Cached,
    Done,
    Failed,
    /// Stopped by a cancel while it ran.
    Cancelled,
    /// Never ran: its job failed or was cancelled first.
    Skipped,
}

/// The colour of a phase: its outline, its tag and its chip.
pub fn phase_role(phase: ActivityPhase) -> ColorRole {
    match phase {
        ActivityPhase::Queued => ColorRole::Muted,
        ActivityPhase::Running => ColorRole::AccentHover,
        ActivityPhase::Cached => ColorRole::Label(5),
        ActivityPhase::Done => ColorRole::Ok,
        ActivityPhase::Failed => ColorRole::Error,
        ActivityPhase::Cancelled => ColorRole::Warn,
        ActivityPhase::Skipped => ColorRole::Faint,
    }
}

/// One full pulse of the running node's glow.
pub const PULSE_PERIOD: Duration = Duration::from_millis(1400);

/// The light that goes over the words of a line that goes on, and the swell of a grey shape: how long one takes, half the
/// width of the light as a share of the words, its strength in the middle, and how far a shape steps back.
pub const SHEEN_PERIOD: Duration = Duration::from_secs(2);
pub const SHEEN_SPREAD: f32 = 0.3;
pub const SHEEN_PEAK: f32 = 0.6;
pub const SHAPE_FADE: f32 = 0.5;

/// The spinner: one turn, the time from one picture of it to the next (about 60 a second, at most about 70 on a
/// faster display), and its shape as shares of its box and of a turn.
pub const SPIN_PERIOD: Duration = Duration::from_millis(1000);
pub const SPIN_PACE: Duration = Duration::from_millis(12);
pub const SPIN_RADIUS: f32 = 0.375;
pub const SPIN_STROKE: f32 = 0.125;
pub const SPIN_ARC: f32 = 0.28;
pub const SPIN_TRACK: f32 = 0.25;
pub const SPIN_STEPS: f32 = 48.0;
/// The running node's outline, and the thinner outline of every other phase.
pub const ACTIVE_EDGE: f32 = 3.0;
pub const STATE_EDGE: f32 = 1.5;
/// The running node's glow: blur radius, extra spread and its opacity at the pulse's low and high point.
pub const GLOW_BLUR: f32 = 26.0;
pub const GLOW_SPREAD: f32 = 2.0;
pub const GLOW_ALPHA_LOW: f32 = 0.28;
pub const GLOW_ALPHA_HIGH: f32 = 0.7;
/// What moves is redrawn this often: with each refresh of the display at 60 Hz, and with every second or fourth one of a
/// display so fast that they fit in this time.
pub const MOTION_PACE: Duration = Duration::from_micros(17_500);
/// The same while a run uses the graphics card or frames come late: about 30 redraws a second, the spinner's too.
pub const MOTION_PACE_SLOW: Duration = Duration::from_micros(33_333);
/// The share of the pulse a glow rests at with reduced motion.
pub const GLOW_STILL: f32 = 0.6;
/// A running node without a step count: the share of the progress bar that sweeps with the pulse, and the opacity
/// of the whole bar where nothing may move.
pub const PROGRESS_SWEEP: f32 = 0.25;
pub const PROGRESS_STILL_ALPHA: f32 = 0.5;

/// Living wires. While a node runs, dashes travel along the wires into it, in the colour of each wire: the length
/// of a dash, the gap after it (graph units) and how fast they move (graph units a second).
pub const FLOW_DASH: f32 = 11.0;
pub const FLOW_GAP: f32 = 15.0;
pub const FLOW_SPEED: f32 = 78.0;
/// How thick a dash is, in wire widths.
pub const FLOW_DASH_WIDTH: f32 = 1.9;
/// Such a wire's own line steps back to this opacity, so the dashes on it stand out.
pub const FLOW_LINE_ALPHA: f32 = 0.3;
/// The soft glow along it: its width in wire widths and its opacity at the pulse's low and high point.
pub const FLOW_GLOW_WIDTH: f32 = 6.0;
pub const FLOW_GLOW_LOW: f32 = 0.1;
pub const FLOW_GLOW_HIGH: f32 = 0.22;
/// How long dashes take to appear and to go.
pub const FLOW_FADE: Duration = Duration::from_millis(240);
/// The light around a socket that feeds a running node: its size in dots and its opacity.
pub const FLOW_SOCKET_HALO: f32 = 2.3;
pub const FLOW_SOCKET_ALPHA: f32 = 0.34;

/// When a node finishes, one pulse of light travels along each of its output wires: its speed (graph units a
/// second), and the shortest and longest time a wire takes whatever its length.
pub const TRAVEL_SPEED: f32 = 760.0;
pub const TRAVEL_MIN: Duration = Duration::from_millis(440);
pub const TRAVEL_MAX: Duration = Duration::from_millis(820);
/// The tail it draws (graph units), how thick it is (in wire widths) and in how many steps it fades, and the light
/// around its head: the size of the head (in wire widths), the blur and the spread (graph units) and its opacity.
pub const TRAVEL_TAIL: f32 = 90.0;
pub const TRAVEL_TAIL_WIDTH: f32 = 2.4;
pub const TRAVEL_TAIL_STEPS: usize = 10;
pub const TRAVEL_HEAD: f32 = 5.2;
pub const TRAVEL_GLOW_BLUR: f32 = 10.0;
pub const TRAVEL_GLOW_SPREAD: f32 = 4.0;
pub const TRAVEL_GLOW_ALPHA: f32 = 0.8;
/// A node that finished before the pulse reached it sends its own on when it arrives, at most this much late.
pub const TRAVEL_LAG: Duration = Duration::from_millis(600);
/// A node that finishes again and again (the elements of a list, the rounds of a loop) sends one pulse in this time.
pub const TRAVEL_REST: Duration = Duration::from_millis(700);
/// Wires with a pulse at once, at most.
pub const TRAVEL_WIRES: usize = 160;
/// The canvas between a running node's outline and the selection ring around it (screen px).
pub const SELECTED_GAP: f32 = 2.0;
/// How long the socket of a required input pulses when a Run is refused for it.
pub const MISSING_PULSE: Duration = Duration::from_millis(1800);
/// A queued node is washed with the canvas colour by this share; a skipped one (it never ran) too.
pub const QUEUED_WASH: f32 = 0.38;
/// How strong a finished or cached node's outline is (every other phase's is full strength).
pub const SETTLED_EDGE_ALPHA: f32 = 0.55;

/// The in-node progress bar along the bottom of the title band.
pub const PROGRESS_HEIGHT: f32 = 4.0;
pub const PROGRESS_TRACK_ALPHA: f32 = 0.25;

/// The tag above the node's top-right corner: height, gap above the card, side padding, the type
/// role of its text, and the opacity of its backdrop.
pub const TAG_HEIGHT: f32 = 20.0;
pub const TAG_GAP: f32 = 5.0;
pub const TAG_PAD: f32 = 7.0;
pub const TAG_DOT: f32 = 6.0;
pub const TAG_TYPE: TypeRole = TypeRole::UiSmallStrong;
pub const TAG_BACKDROP: f32 = 0.94;
/// How far above the card's top edge a tag starts, in its own heights, where the title leaves it no room in the header.
pub const TAG_OVER_EDGE: f32 = 1.15;
/// Below this zoom a tag is a bare coloured dot (its text would be unreadable).
pub const TAG_TEXT_MIN_ZOOM: f32 = 0.45;

/// A run preview sits in its node, under the rows at the card's width (`geometry::preview_rect`); below
/// this zoom it is not drawn.
pub const PREVIEW_MIN_ZOOM: f32 = 0.3;

/// Nodes an agent (an MCP client or the CLI) just edited: their colour, how long the highlight
/// stays at full strength and then fades, the outline and the glow around the card.
pub const AGENT_ROLE: ColorRole = ColorRole::Label(7);
pub const AGENT_HOLD: Duration = Duration::from_millis(2600);
pub const AGENT_FADE: Duration = Duration::from_millis(1800);
pub const AGENT_EDGE: f32 = 2.5;
pub const AGENT_GLOW_BLUR: f32 = 22.0;
pub const AGENT_GLOW_ALPHA: f32 = 0.6;

/// The edge indicator that points at an off-screen running node: pill height, distance from the
/// canvas edge and width (screen px).
pub const INDICATOR_HEIGHT: f32 = 30.0;
pub const INDICATOR_WIDTH: f32 = 210.0;
pub const INDICATOR_INSET: f32 = 14.0;
/// Space reserved at the canvas's bottom-right for the minimap and the zoom controls (screen px, width).
pub const INDICATOR_RESERVED_WIDTH: f32 = 320.0;
/// Zoom the view goes to when it pans to a node and the current zoom is too small to read it.
pub const REVEAL_MIN_ZOOM: f32 = 0.6;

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
/// The running node's outline, and the thinner outline of every other phase.
pub const ACTIVE_EDGE: f32 = 3.0;
pub const STATE_EDGE: f32 = 1.5;
/// The running node's glow: blur radius, extra spread and its opacity at the pulse's low and high point.
pub const GLOW_BLUR: f32 = 26.0;
pub const GLOW_SPREAD: f32 = 2.0;
pub const GLOW_ALPHA_LOW: f32 = 0.28;
pub const GLOW_ALPHA_HIGH: f32 = 0.7;
/// Redraw rate while something animates (the glow pulse, an agent highlight fading): the pulse is
/// one swell per 1.4 s, so 30 frames per second are smooth and half the cost of every vsync.
pub const REDRAW_INTERVAL: Duration = Duration::from_millis(33);
/// A node that failed in the last run: a slim Error accent this high along the top of its title band
/// (the message is in its hover card), never a band under its rows.
pub const FAIL_ACCENT: f32 = 3.0;
/// How long the socket of a required input pulses when a Run is refused for it.
pub const MISSING_PULSE: Duration = Duration::from_millis(1800);
/// A queued node is washed with the canvas colour by this share; a skipped one (it never ran) too, with a
/// dashed outline.
pub const QUEUED_WASH: f32 = 0.38;
/// A finished or cached node's outline opacity (the running and failed ones are full strength).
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

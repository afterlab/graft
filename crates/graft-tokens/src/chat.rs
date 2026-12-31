//! The chat of the Assistant panel: shares and times. Its lengths are [`crate::Size`]s.

use std::time::Duration;

/// The widest a message of the user gets, as a share of the column.
pub const BUBBLE_SHARE: f32 = 0.85;

/// Headings of an answer, by level from 1: the size (design px) of each.
pub const HEADINGS: [f32; 3] = [16.0, 14.0, 13.0];

/// Space between two paragraphs of an answer.
pub const PARAGRAPH_GAP: f32 = 10.0;

/// The panel takes what a turn said at most this often: once a frame.
pub const EVERY: Duration = Duration::from_millis(16);

/// The panel asks again this often whether the assistant is at work, for the dot of the tab and the button.
pub const WATCH: Duration = Duration::from_millis(400);

/// Reading says how far it is after this long; before, it is "Thinking".
pub const READING_SHOWN_AFTER: Duration = Duration::from_secs(3);

/// A finished run's pictures are in Outputs within this time; the grey shape in their place goes after it.
pub const RESULTS_WITHIN: Duration = Duration::from_secs(3);

/// Copy shows a check for this long.
pub const COPIED: Duration = Duration::from_millis(1500);

/// Over and under the words of a line of work: with the 17 px of a line of text the row is 24 px.
pub const LINE_PAD: f32 = 3.5;

/// From the edge of a small button to its icon.
pub const ICON_INSET: f32 = 5.0;

/// The grey shapes of a chat that is being read, as shares of the column: a message, then the lines of an answer.
pub const SKELETON: [f32; 4] = [0.55, 0.9, 0.96, 0.6];

/// Lines of a tool's answer that its details show.
pub const RESULT_LINES: usize = 12;

/// Results of earlier runs that "@" offers.
pub const RECENT_RESULTS: usize = 6;

/// The room under the last message: a share of the height the messages have, at least and at most (design px).
pub const ROOM_SHARE: f32 = 0.16;
pub const ROOM_LEAST: f32 = 32.0;
pub const ROOM_MOST: f32 = 96.0;

/// The attachments in the box get at most this share of the panel's height before they scroll.
pub const TILES_SHARE: f32 = 0.4;

/// Under this height (design px) the panel shows each attachment in one line.
pub const LOW_PANEL: f32 = 400.0;

/// The large view of a picture leaves this share of the window free at each side.
pub const LOOK_MARGIN: f32 = 0.06;

/// Behind the large view of a picture.
pub const LOOK_SCRIM: f32 = 0.88;

/// The rows of the model list get at most this share of the window's height.
pub const PICKER_SHARE: f32 = 0.6;

/// Letters of a file name under an attachment; a longer one is cut in the middle.
pub const TILE_NAME: usize = 16;

/// Lines of a text file its tile shows.
pub const TILE_LINES: usize = 4;

/// Rows the message box grows to before it scrolls.
pub const BOX_ROWS: usize = 8;

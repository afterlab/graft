//! The run side of the app outside the canvas: the board of jobs the engine reported (`board`),
//! the Queue panel over it (`queue` with its list in `stages` and the selected job in `details`) and the
//! running-node segment of the status bar (`status`).
//! The canvas keeps its own per-node view of the same events (`canvas::runinfo`) for the cards.

mod board;
mod details;
mod queue;
mod stages;
mod status;

pub use board::{
    BatchState, BatchTag, Drained, JobRun, Part, Progress, RunBoard, Tally, time_left_words,
};
pub use queue::QueuePanel;
pub(crate) use queue::{back_words, bring_back, pause_words, progress_words};
pub use status::{RunSegment, packs_missing, running_segment, running_text, running_words};

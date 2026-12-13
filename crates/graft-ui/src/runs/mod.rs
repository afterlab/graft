//! The run side of the app outside the canvas: the board of jobs the engine reported (`board`),
//! the Queue panel over it (`queue`, batches grouped) and the running-node segment of the status bar (`status`).
//! The canvas keeps its own per-node view of the same events (`canvas::runinfo`) for the cards.

mod board;
mod queue;
mod status;

pub use board::{BatchTag, RunBoard};
pub use queue::QueuePanel;
pub use status::{packs_missing, running_segment, running_words};

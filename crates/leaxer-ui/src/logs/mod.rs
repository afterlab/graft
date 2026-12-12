//! The log console (A7): the bridge's log ring as a filterable virtual list: levels, source tags
//! (worker environments, the scheduler, documents, approvals), search, follow/pause and copy.

mod panel;
mod render;

pub use panel::LogPanel;

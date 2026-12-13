//! The log console: the bridge's log ring as a filterable virtual list: levels, source tags
//! (worker environments, the scheduler, documents, approvals), search, follow/pause and copy.

mod names;
mod panel;
mod render;

pub(crate) use names::readable as source_name;

pub use panel::LogPanel;

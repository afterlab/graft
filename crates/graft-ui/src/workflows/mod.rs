//! The two panels of the left sidebar that list workflows.
//!
//! Workflows (`panel`, `render`) is the user's own work as a file tree: the recent files, the workflows folder and
//! the folders opened beside it. It shows what is on disk (`scan`) and follows it (`watch`); `files` makes,
//! renames, moves, copies and throws away files and folders there.
//!
//! Templates (`templates`) is what ships with Graft by model family (`families`): the examples folder and the
//! starter templates (every `assets/templates/*.graft`, embedded at build time, so a family package ships its
//! template by adding a file).
//!
//! Headings and folders fold (`folds`), and each panel has one search over all of it. A click shows a workflow in
//! the preview tab (a setting), a double click or Enter opens it.

mod families;
mod files;
mod folds;
mod panel;
mod render;
mod scan;
mod templates;
#[cfg(test)]
mod tests;
mod watch;

pub(crate) use folds::Folds;
pub use panel::WorkflowsPanel;
pub(crate) use scan::walk;
pub use templates::TemplatesPanel;
pub(crate) use watch::Watch;

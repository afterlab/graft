//! The Workflows panel (left sidebar): the user's own workflows (recent files and the project folders), then
//! the shipped ones by model family: the examples folder and the starter templates (every
//! `assets/templates/*.graft`, embedded at build time, so a family package ships its template by adding a
//! file). One list under headings that fold, with one search over all of it. A click shows a workflow in the
//! preview tab (a setting), a double click or Enter opens it: a file in its tab, a template as a new workflow.

mod families;
mod folds;
mod panel;
mod render;
mod scan;

pub use panel::WorkflowsPanel;

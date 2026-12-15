//! The Workflows panel (left sidebar): the workflows on disk (recent files and the examples folder) and the
//! starter templates (every `assets/templates/*.graft`, embedded at build time, so a family package ships
//! its template by adding a file), in one list under headings with one search. A click selects, a double
//! click or Enter opens: a file in its tab, a template as a new workflow.

mod panel;
mod render;
mod scan;

pub use panel::WorkflowsPanel;

//! App mode (A7): a form generated from a graph's declared interface (inputs in their groups and
//! order, outputs below), a Run button that starts a job with those values as the run's interface
//! inputs, live status, and the viewer with this graph's outputs. It is for people who run graphs
//! rather than build them; the graph panel and this one never edit each other's state.

mod fields;
mod panel;
mod render;
mod run;
mod widgets;

pub use panel::{AppModeEvent, AppModePanel};

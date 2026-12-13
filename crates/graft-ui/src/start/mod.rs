//! The start screen (A7): templates, recent graphs and open/new. Opening is reported as a
//! [`StartEvent`]; the shell hands the graph to the engine, so the screen never touches a document.

mod recent;
mod screen;
mod templates;

pub use recent::{Recent, RecentStore};
pub use screen::{StartEvent, StartScreen};
pub use templates::{Template, open_dir, templates};

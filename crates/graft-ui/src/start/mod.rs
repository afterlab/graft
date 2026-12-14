//! The start screen: templates, recent graphs and open/new. Opening is reported as a
//! [`StartEvent`]; the shell hands the graph to the engine, so the screen never touches a document.

mod recent;
mod screen;
pub(crate) mod templates;

pub use recent::{Recent, RecentStore};
pub use screen::{StartEvent, StartScreen};
pub use templates::open_dir;
#[cfg(feature = "dev")]
pub use templates::templates;

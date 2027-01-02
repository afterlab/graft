//! The Start page: the last workflows first, a first picture for somebody new, and every template with a search. Opening
//! is reported as a [`StartEvent`]; the shell hands the graph to the engine, so the page never touches a document.

mod cards;
mod faces;
mod first;
mod recent;
pub(crate) mod save_template;
mod screen;
mod sections;
pub(crate) mod templates;
#[cfg(test)]
mod tests;
pub(crate) mod yours;
#[cfg(test)]
mod yours_tests;

pub use recent::{Recent, RecentStore};
pub use screen::{StartEvent, StartScreen};
pub use templates::open_dir;
#[cfg(feature = "dev")]
pub use templates::templates;

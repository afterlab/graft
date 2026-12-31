//! Models in the window: the library with what is installed ([`library`]), the small panel beside the canvas ([`side`]),
//! the picker of a model input ([`picker`]), the page of a file ([`info`]) and the downloads ([`downloads`]).
//!
//! The registry scans and hashes in the background; what is on this PC is read once for all of them ([`shelf`]). A file
//! dragged onto the canvas becomes a loader node; `loader::LoaderRequest` builds the edit the canvas applies.

pub(crate) mod controls;
#[cfg(any(test, feature = "dev"))]
pub(crate) mod demo;
mod dialog;
pub(crate) mod downloads;
pub(crate) mod folders;
pub(crate) mod info;
pub mod library;
pub(crate) mod loader;
pub(crate) mod picker;
pub(crate) mod shelf;
mod side;
mod view;
pub(crate) mod words;

pub use dialog::picker_popover;
#[cfg(test)]
pub(crate) use downloads::need;
pub(crate) use downloads::{Status, coming, status};
pub use loader::{LoaderRequest, ModelDrag, input_of_loader};
pub use picker::ModelPicker;
pub use side::{ModelsClosed, ModelsPanel};
pub use view::arch_label;

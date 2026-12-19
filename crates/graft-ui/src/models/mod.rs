//! The Models panel: one list with what the workflow on screen needs, the downloads, the loaded models, every
//! model file the registry knows and what can be downloaded. A press on a file shows its details in the same
//! place; a row dragged onto the canvas creates a loader node. The Storage page and the picker popover of
//! the loader nodes belong to it.
//!
//! The registry scans and hashes in the background; the panel only reads it (and never writes into
//! a model folder). Loader creation is reported as a [`ModelsEvent`]; `loader::LoaderRequest`
//! builds the edit transaction the canvas applies.

pub(crate) mod info;
mod loaded;
mod loader;
pub(crate) mod manage;
mod panel;
pub(crate) mod picker;
mod render;
mod view;

pub use loader::{LoaderRequest, ModelDrag, input_of_loader};
mod declared;
mod dialog;
pub(crate) mod downloads;
mod empty;

pub use dialog::picker_popover;
pub use downloads::DownloadBoard;
#[cfg(test)]
pub(crate) use downloads::need;
pub(crate) use downloads::{Status, status};
pub use panel::{ModelsEvent, ModelsPanel};
pub use view::arch_label;

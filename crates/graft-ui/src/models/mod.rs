//! The model browser: every model file the registry knows, with the badges its header gave it
//! (architecture, prediction type, precision, adapter kind), the rule that matched ("why"), hashing
//! progress, a details pane beside the list, a Storage page, and a drag source that creates a loader node.
//!
//! The registry scans and hashes in the background; the panel only reads it (and never writes into
//! a model folder). Loader creation is reported as a [`ModelsEvent`]; `loader::LoaderRequest`
//! builds the edit transaction the canvas applies.

pub(crate) mod info;
mod loader;
pub(crate) mod manage;
mod panel;
pub(crate) mod picker;
mod render;
mod view;

pub use loader::{LoaderRequest, ModelDrag, kind_of_loader};
mod declared;
mod dialog;
pub(crate) mod downloads;
mod empty;

pub use dialog::{models_dialog, picker_popover};
#[cfg(test)]
pub(crate) use downloads::card_bounds as downloads_card_bounds;
pub(crate) use downloads::settle_needs;
pub use downloads::{DownloadBoard, downloads_card, toast_lift};
pub use panel::{ModelsEvent, ModelsPanel};
pub use view::arch_label;

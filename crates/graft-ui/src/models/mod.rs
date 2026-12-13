//! The model browser (A7): every model file the registry knows, with the badges its header gave it
//! (architecture, prediction type, precision, adapter kind), the rule that matched ("why"), hashing
//! progress, a details pane, and a drag source that creates a loader node.
//!
//! The registry scans and hashes in the background; the panel only reads it (and never writes into
//! a model folder). Loader creation is reported as a [`ModelsEvent`]; `loader::LoaderRequest`
//! builds the edit transaction the canvas applies.

mod details;
mod loader;
mod panel;
mod render;
mod view;

pub use loader::{LoaderRequest, ModelDrag, kind_of_loader, loader_for};
mod declared;
mod dialog;
mod downloads;
mod empty;

pub use dialog::{models_dialog, picker_popover};
pub use downloads::{downloads_card, DownloadBoard, DownloadItem};
pub use panel::{Mode, ModelsEvent, ModelsPanel};
pub use view::{Badge, Row, arch_label};

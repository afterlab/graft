//! The Storage page of the Models panel: disk use per model folder, files with the same SHA-256 and
//! move-to-trash with a confirmation, and extra model folders imported from ComfyUI's
//! `extra_model_paths.yaml`, a ComfyUI folder or an Automatic1111 / Forge install. The registry
//! never writes into a model folder; only a delete you confirm (to the OS trash) touches files.

mod import;
mod panel;
pub(crate) mod scan;
pub(crate) mod trash;

pub(crate) use panel::StoragePage;

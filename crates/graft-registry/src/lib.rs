//! Plugin/node registry and model registry.
//!
//! - [`nodes`]: plugin discovery, manifest validation, version resolution, search and the
//!   implementation hashes that enter cache keys. Nothing here starts Python.
//! - [`models`]: configured model roots, header-only detection (safetensors and GGUF; pickles are
//!   never parsed), SHA-256 hashing cached by (path, size, mtime), a persisted index and a folder
//!   watcher. Model roots are only ever read.

pub mod error;
pub mod models;
pub mod nodes;
pub mod watch;

pub use error::RegistryError;
pub(crate) use error::HeaderError;
pub use models::*;
pub use nodes::*;
pub use watch::FolderWatcher;

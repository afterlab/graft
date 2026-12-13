//! Errors of the registry crate.

use std::path::PathBuf;

#[derive(Debug, thiserror::Error)]
pub enum RegistryError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("manifest: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Invalid(String),
    #[error("watching {path}: {message}")]
    Watch { path: PathBuf, message: String },
}

/// Why a model file's header could not be read. The scanner turns these into an `unsupported`
/// fingerprint instead of failing the scan, so one damaged download never hides the other files.
#[derive(Debug, thiserror::Error)]
pub(crate) enum HeaderError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("not a valid file: {0}")]
    Malformed(String),
    #[error("truncated file: {0}")]
    Truncated(String),
}

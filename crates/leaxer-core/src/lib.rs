//! The engine facade. UI, CLI and MCP depend on this crate (and on nothing below it) for engine
//! work. [`EngineApi`] has two implementations: [`LocalEngine`] (in-process) and `IpcEngine` in
//! `leaxer-ipc` (attached to a running app). Normative prose: `docs/contracts/core-api.md`.

pub mod api;
pub mod approvals;
pub mod bundle;
pub mod config;
pub mod credentials;
pub mod events;
pub mod hub;
pub mod local;
pub mod policy;
pub mod remembered;
mod util;

pub use api::*;
pub use approvals::*;
pub use bundle::{BundleFile, BundleReport, BUNDLE_DOC};
pub use config::*;
pub use credentials::{CredentialError, CredentialStore};
pub use events::*;
pub use local::*;
pub use policy::{headless_decision, RunConsent};
pub use remembered::{subject_hash, RememberedStore};

pub use leaxer_engine::{CacheMode, JobId, JobSnapshot, JobStatus, NodeRunState, OutputKind, OutputRecord};
pub use leaxer_graph as graph;
pub use leaxer_registry::{ModelEntry, ModelQuery, NodeQuery, NodeSummary};
pub use leaxer_types as types;

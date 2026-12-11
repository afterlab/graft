//! The engine facade. UI, CLI and MCP depend on this crate (and on nothing below it) for engine
//! work. [`EngineApi`] has two implementations: [`LocalEngine`] (in-process) and `IpcEngine` in
//! `leaxer-ipc` (attached to a running app). Normative prose: `docs/contracts/core-api.md`.

pub mod api;
pub mod approvals;
pub mod config;
pub mod events;
pub mod local;

pub use api::*;
pub use approvals::*;
pub use config::*;
pub use events::*;
pub use local::*;

pub use leaxer_engine::{CacheMode, JobId, JobSnapshot, JobStatus, NodeRunState, OutputKind, OutputRecord};
pub use leaxer_graph as graph;
pub use leaxer_registry::{ModelEntry, ModelQuery, NodeQuery, NodeSummary};
pub use leaxer_types as types;

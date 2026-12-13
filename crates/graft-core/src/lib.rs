//! The engine facade. UI, CLI and MCP depend on this crate (and on nothing below it) for engine
//! work. [`EngineApi`] has two implementations: [`LocalEngine`] (in-process) and `IpcEngine` in
//! `graft-ipc` (attached to a running app). Normative prose: `docs/contracts/core-api.md`.

pub mod agents;
pub mod api;
pub mod approval_policy;
pub mod approvals;
pub mod bundle;
pub mod config;
pub mod credentials;
pub mod events;
pub mod gitsrc;
pub mod hub;
pub mod local;
pub mod models;
pub mod plugin_roots;
pub mod plugin_caps;
pub mod plugin_git;
pub mod plugins;
pub mod policy;
pub mod remembered;
mod util;

pub use agents::{AgentPresence, AgentsSection, AttachedAgent};
pub use api::*;
pub use approval_policy::{ApprovalMode, ApprovalRow, ApprovalsSection};
pub use approvals::*;
pub use bundle::{BundleFile, BundleReport, BUNDLE_DOC};
pub use config::*;
pub use credentials::{CredentialError, CredentialStore};
pub use events::*;
pub use local::*;
pub use models::*;
pub use plugin_roots::{builtin_pack_roots, user_plugin_root};
pub use plugin_caps::*;
pub use plugin_git::*;
pub use plugins::*;
pub use policy::{headless_decision, RunConsent};
pub use remembered::{subject_hash, RememberedStore};

pub use graft_engine::{CacheMode, FreeReport, JobId, JobSnapshot, JobStatus, MemUse, MemoryState, NodeRunState, OutputKind, OutputRecord, ResidentModel};
pub use graft_protocol::{FreeMode, Residency, Tier};
pub use graft_workers::{torch_set_label, uv_pin, EnvEvent, EnvId, EnvInfo, EnvState, FailureKind, PlanStep, SetupFailure, SetupPlan, SetupProgress, StepKey, StepState};
pub use graft_graph as graph;
pub use graft_registry::{ModelEntry, ModelQuery, NodeQuery, NodeSummary};
pub use graft_types as types;

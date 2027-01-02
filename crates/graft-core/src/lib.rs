//! The engine facade. UI, CLI and MCP depend on this crate (and on nothing below it) for engine
//! work. [`EngineApi`] has two implementations: [`LocalEngine`] (in-process) and `IpcEngine` in
//! `graft-ipc` (attached to a running app). Normative prose: `docs/contracts/core-api.md`.

pub mod agents;
pub mod api;
pub mod approval_policy;
pub mod approvals;
pub mod assets;
pub mod bundle;
pub mod cards;
pub mod config;
pub mod config_file;
pub mod credentials;
pub mod download;
pub mod events;
pub mod gitsrc;
pub mod hub;
pub mod import;
pub mod installed;
pub mod library_art;
pub mod local;
pub mod marks;
pub mod models;
pub mod numbers;
pub mod plugin_caps;
pub mod plugin_git;
pub mod plugin_roots;
pub mod plugins;
pub mod policy;
pub mod prepare;
pub mod program_folder;
pub mod project;
pub mod publish_trust;
pub mod remembered;
pub mod results;
pub mod runs;
pub mod save_folders;
mod scrub;
mod sends;
pub mod sources;
pub mod tabs;
pub mod templates;
pub mod trash_bin;
mod util;
pub mod variables;

pub use agents::ASSISTANT;
pub use agents::AgentPresence;
pub(crate) use agents::AgentsSection;
pub use api::*;
pub use approval_policy::{ApprovalMode, ApprovalRow, ApprovalsSection};
pub use approvals::*;
pub use assets::{Assets, AssetsExt};
pub use bundle::{BUNDLE_DOC, BundleReport, workflow_id_in};
pub use cards::*;
pub use config::*;
pub use credentials::CredentialStore;
pub use events::*;
/// What `EngineApi::asset_report` says.
pub use graft_graph::AssetReport;
pub use import::*;
pub use installed::*;
pub use local::*;
pub use marks::OutputMarks;
pub use models::*;
pub use numbers::*;
pub use plugin_caps::*;
pub use plugin_git::*;
pub(crate) use plugin_roots::builtin_pack_roots;
pub use plugins::*;
pub use policy::RunConsent;
pub(crate) use policy::headless_decision;
pub use prepare::*;
pub use publish_trust::PublishTrust;
pub use remembered::subject_hash;
pub use results::*;
pub use runs::*;
pub use tabs::*;
pub use variables::{VariableError, VariableInfo, VariableName, Variables};

pub use graft_engine::records;
pub use graft_engine::{
    CacheMode, FreeReport, JobId, JobSnapshot, JobStatus, MemUse, MemoryState, NO_LONGER_KEPT,
    NodeRunState, OutputKind, OutputRecord, PauseReason, QueueFault, QueuePause, ResidentModel,
    StepEvent, StepRequest, StepRun, StepStop, StepWriter, StorageCleared, StorageLimits,
    StorageState, StorageUse,
};
pub use graft_graph as graph;
pub use graft_protocol::{ErrorInfo, ErrorKind, FreeMode, Residency, Tier};
pub use graft_registry::models::sidecar::ModelDefaults;
pub use graft_registry::{
    ASSISTANT_FOLDERS, HashState, LanguageModel, ModelEntry, ModelQuery, NodeQuery, NodeSummary,
    language_model,
};
pub use graft_types as types;
pub use graft_workers::{
    EnvEvent, EnvId, EnvInfo, EnvState, FailureKind, OldEnv, PlanStep, SetupFailure, SetupPlan,
    SetupProgress, StepKey, StepState, host, torch_set_label, uv_pin,
};

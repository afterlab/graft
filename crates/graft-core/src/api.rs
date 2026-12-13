//! `EngineApi`: the one interface behind the UI, `graft run` and `graft mcp`.

use crate::{ApprovalDecision, ApprovalRequest, EngineEvent};
use graft_engine::{CacheMode, JobId, JobSnapshot, OutputRecord};
use graft_graph::{Applied, Diagnostics, GraphDoc, Origin, Revision, Transaction};
use graft_registry::{ModelEntry, ModelQuery, NodeQuery, NodeSummary};
use graft_types::{NodeSpec, NodeTypeRef, PortName};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(transparent)]
pub struct DocId(pub String);

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DocSource {
    Path { path: PathBuf },
    New { title: String },
    Json { graph: GraphDoc },
    /// Restore the graph embedded in a Graft PNG.
    Png { path: PathBuf },
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DocInfo {
    pub doc: DocId,
    pub title: String,
    pub path: Option<PathBuf>,
    pub revision: Revision,
    pub dirty: bool,
    /// The document the user is looking at (MCP default target).
    pub active: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GraphSource {
    Doc { doc: DocId },
    Graph { graph: GraphDoc },
    Recipe { slug: String },
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", content = "nodes", rename_all = "snake_case")]
pub enum RunTargets {
    #[default]
    AllOutputs,
    Nodes(Vec<String>),
    Interface,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RunRequest {
    pub source: GraphSource,
    /// Interface overrides by interface input name.
    #[serde(default)]
    pub inputs: BTreeMap<PortName, serde_json::Value>,
    /// `node:port=value` style constant overrides (CLI `--set`), applied as a transient transaction.
    #[serde(default)]
    pub set: Vec<(String, serde_json::Value)>,
    #[serde(default)]
    pub targets: RunTargets,
    /// Queue N runs; increment seeds advance per run.
    #[serde(default = "one")]
    pub count: u32,
    #[serde(default)]
    pub priority: i32,
    /// Ignored: side-effect nodes run on runs from the app and the command line, and an agent's run
    /// asks first. Kept for older clients.
    #[serde(default)]
    pub approve_effects: bool,
    /// Consent from the user's own CLI invocation (`graft run --approve`). Honoured only when
    /// `origin` is `Cli`; never persisted (see `approvals.rs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<crate::ApprovalGrant>,
    #[serde(default)]
    pub cache: CacheMode,
    pub origin: Origin,
}

fn one() -> u32 {
    1
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RecipeInfo {
    pub slug: String,
    pub title: String,
    pub description: String,
    pub path: PathBuf,
    pub interface: graft_graph::Interface,
}

#[derive(Clone, Debug, thiserror::Error, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "error", rename_all = "snake_case")]
pub enum CoreError {
    #[error("unknown document {doc:?}")]
    UnknownDocument { doc: DocId },
    #[error("unknown job {job:?}")]
    UnknownJob { job: JobId },
    #[error("unknown node type {ty}")]
    UnknownNodeType { ty: String },
    #[error("{edit}")]
    Edit { edit: graft_graph::EditError },
    #[error("graph is invalid")]
    Invalid { diagnostics: Diagnostics },
    #[error("denied: {reason}")]
    Denied { reason: String },
    #[error("io: {message}")]
    Io { message: String },
    #[error("{message}")]
    Other { message: String },
}

fn unsupported(what: &str) -> CoreError {
    CoreError::Other { message: format!("{what} is not supported by this engine connection") }
}

pub type Result<T, E = CoreError> = std::result::Result<T, E>;

/// Async stream of engine events.
pub type EventStream = async_channel::Receiver<EngineEvent>;

#[async_trait::async_trait]
pub trait EngineApi: Send + Sync {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>>;
    async fn describe_node(&self, ty: NodeTypeRef) -> Result<NodeSpec>;
    async fn list_documents(&self) -> Result<Vec<DocInfo>>;
    async fn open_document(&self, src: DocSource) -> Result<DocId>;
    async fn save_document(&self, doc: DocId, path: Option<PathBuf>) -> Result<PathBuf>;
    async fn get_graph(&self, doc: DocId) -> Result<(Revision, GraphDoc)>;
    async fn edit_graph(&self, doc: DocId, tx: Transaction, base: Option<Revision>, origin: Origin) -> Result<Applied>;
    /// Change the session selection (outside the document and outside undo). Agents use it to point
    /// the user at what they changed; every client sees `selection_changed`.
    async fn set_selection(&self, doc: DocId, op: graft_graph::SelectOp, origin: Origin) -> Result<graft_graph::Selection>;
    async fn undo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>>;
    async fn redo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>>;
    async fn validate(&self, src: GraphSource) -> Result<Diagnostics>;
    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>>;
    async fn cancel(&self, job: JobId) -> Result<()>;
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot>;
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>>;
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>>;
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>>;
    /// Raises an approval in the app and waits. Every engine first checks remembered approvals; a
    /// headless engine then checks the CLI grants of the job that raised it and otherwise denies with
    /// an explanation (policy in `approvals.rs`).
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision>;
    fn subscribe(&self) -> EventStream;

    // Added after the first release of this trait; the defaults keep other implementations building
    // until they forward the calls.

    /// Closes an open document (the caller asked about unsaved changes); the next one becomes active.
    async fn close_document(&self, doc: DocId) -> Result<()> {
        let _ = doc;
        Err(unsupported("close_document"))
    }
    /// The document the user is looking at (the MCP default target).
    async fn set_active_document(&self, doc: DocId) -> Result<()> {
        let _ = doc;
        Err(unsupported("set_active_document"))
    }
    /// "Locate" for a `file.missing` input: points it at `file` (stored next to a saved document).
    async fn locate_file(&self, doc: DocId, target: crate::FileTarget, file: PathBuf, origin: Origin) -> Result<Applied> {
        let _ = (doc, target, file, origin);
        Err(unsupported("locate_file"))
    }
    /// "Export workflow": the document and every input file it names, as a `.zip` or a new folder.
    async fn export_workflow(&self, doc: DocId, target: PathBuf) -> Result<crate::BundleReport> {
        let _ = (doc, target);
        Err(unsupported("export_workflow"))
    }
    /// Opens a bundle (a `.zip` is unpacked into `dest` or a new folder next to it).
    async fn import_workflow(&self, bundle: PathBuf, dest: Option<PathBuf>) -> Result<DocId> {
        let _ = (bundle, dest);
        Err(unsupported("import_workflow"))
    }

    // Memory control (status bar, Run menu, resident-model card). The scheduler still swaps models by
    // itself; these are overrides. `EngineEvent::Memory` streams every change.

    /// VRAM and RAM used / total and every resident model (tier, size, in use, residency).
    async fn model_state(&self) -> Result<graft_engine::MemoryState> {
        Err(unsupported("model_state"))
    }
    /// Frees VRAM in every running worker: `offload` (to RAM), `unload` (out of the worker) or `trim`
    /// (offload until `target_free_gb` is free). Models in use or kept loaded stay.
    async fn free_vram(&self, mode: graft_protocol::FreeMode, target_free_gb: Option<f64>) -> Result<graft_engine::FreeReport> {
        let _ = (mode, target_free_gb);
        Err(unsupported("free_vram"))
    }
    /// Unloads every model not in use, kept-loaded ones included ("Unload All Models").
    async fn unload_all(&self) -> Result<()> {
        Err(unsupported("unload_all"))
    }
    /// Unloads one resident model (`ResidentModel.env` and `.key` from `model_state`).
    async fn unload_model(&self, env: String, key: String) -> Result<()> {
        let _ = (env, key);
        Err(unsupported("unload_model"))
    }

    // Declared model downloads (contract: core-api.md §8).

    /// Every model the loaded plugins declare, with its install state and download plan.
    async fn list_declared_models(&self) -> Result<Vec<crate::DeclaredModelInfo>> {
        Err(unsupported("list_declared_models"))
    }
    /// Downloads declared models after the user's consent (size, source and licence shown first);
    /// waits until they are installed. Progress streams as `EngineEvent::ModelDownload`.
    async fn download_models(&self, req: crate::ModelDownloadRequest) -> Result<crate::ModelDownloadReport> {
        let _ = req;
        Err(unsupported("download_models"))
    }
    /// Stops a running download; what arrived is kept and the next download resumes it.
    async fn cancel_model_download(&self, plugin: String, model: String) -> Result<bool> {
        let _ = (plugin, model);
        Err(unsupported("cancel_model_download"))
    }

    // Plugin management (contract: core-api.md §7).

    /// Every plugin found: built-in, from the plugin folders and installed by the user.
    async fn list_plugins(&self) -> Result<Vec<crate::PluginInfo>> {
        Err(unsupported("list_plugins"))
    }
    /// Re-reads the plugin folders: rebuilds manifests whose code changed, replaces the node registry
    /// (open documents see the new specs at once) and stops the workers of changed plugins.
    async fn reload_plugins(&self, opts: crate::ReloadOptions) -> Result<crate::ReloadReport> {
        let _ = opts;
        Err(unsupported("reload_plugins"))
    }
    /// Installs a plugin from a git URL or a local path into the user's plugin folder.
    async fn add_plugin(&self, req: crate::AddPlugin) -> Result<crate::PluginAction> {
        let _ = req;
        Err(unsupported("add_plugin"))
    }
    /// Pulls (git) or copies again (path) an installed plugin from where it came from.
    async fn update_plugin(&self, name: String) -> Result<crate::PluginAction> {
        let _ = name;
        Err(unsupported("update_plugin"))
    }
    /// Removes a plugin installed by the user.
    async fn remove_plugin(&self, name: String) -> Result<crate::PluginAction> {
        let _ = name;
        Err(unsupported("remove_plugin"))
    }

    // Git plugin sources (contract: core-api.md §7a).

    /// The tags and branches of a plugin's git repository (nothing is downloaded but the ref list).
    async fn plugin_versions(&self, source: String) -> Result<crate::PluginVersions> {
        let _ = source;
        Err(unsupported("plugin_versions"))
    }
    /// What installing `source` at `version` would install (repository, version, exact commit).
    async fn resolve_plugin(&self, req: crate::ResolvePlugin) -> Result<crate::ResolvedPlugin> {
        let _ = req;
        Err(unsupported("resolve_plugin"))
    }
    /// What a plugin at an exact commit can do (side-effect nodes, pickle loading, network, other programs,
    /// its environment, model downloads), read from its files. Fetches the commit into the plugin store when
    /// it is not there (nothing of it runs).
    async fn plugin_capabilities(&self, req: crate::CapabilityRequest) -> Result<crate::PluginCapabilities> {
        let _ = req;
        Err(unsupported("plugin_capabilities"))
    }
    /// Plugin versions in the store that no plugins.lock entry and no open document uses. `apply: false` only
    /// lists them; `apply: true` deletes them (the app and the command line ask the user first; any other
    /// origin goes through the approval queue).
    async fn plugin_gc(&self, apply: bool, origin: graft_graph::Origin) -> Result<crate::PluginGcReport> {
        let _ = (apply, origin);
        Err(unsupported("plugin_gc"))
    }
    /// The plugins a workflow records (`requires.plugins`) that are missing or installed differently.
    async fn check_plugins(&self, graph: GraphSource) -> Result<crate::PluginCheck> {
        let _ = graph;
        Err(unsupported("check_plugins"))
    }
    /// Installs what `check_plugins` lists, exactly as recorded (asks first, see `AddPlugin.origin`).
    async fn sync_plugins(&self, req: crate::PluginSync) -> Result<crate::SyncReport> {
        let _ = req;
        Err(unsupported("sync_plugins"))
    }
    /// `export_workflow` with options (vendor the plugin sources).
    async fn export_workflow_with(&self, doc: DocId, target: PathBuf, opts: crate::ExportOptions) -> Result<crate::BundleReport> {
        if !opts.vendor_plugins {
            return self.export_workflow(doc, target).await;
        }
        Err(unsupported("export_workflow_with"))
    }
}

/// A node type written in full (`graft.core@1.0/Sampler`) or by a unique short id (`Sampler`), as
/// `graft nodes describe` and MCP `describe_node` take it.
pub async fn resolve_node_type(api: &dyn EngineApi, text: &str) -> std::result::Result<NodeTypeRef, String> {
    if text.contains('/') {
        return text.parse();
    }
    let q = NodeQuery { query: text.to_owned(), limit: Some(1000), ..NodeQuery::default() };
    let found: Vec<String> = api.search_nodes(q).await.map_err(|e| e.to_string())?.into_iter().map(|n| n.ty).collect();
    let id = |t: &String| t.rsplit('/').next().unwrap_or_default().to_owned();
    let mut same: Vec<&String> = found.iter().filter(|t| id(t) == text).collect();
    if same.is_empty() {
        same = found.iter().filter(|t| id(t).eq_ignore_ascii_case(text)).collect();
    }
    match same.as_slice() {
        [one] => one.parse(),
        [] => Err(format!("no node type is called {text:?}")),
        many => Err(format!("{text:?} names several node types: {}", many.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(", "))),
    }
}

//! `EngineApi`: the one interface behind the UI, `graft run` and `graft mcp`.

use crate::{ApprovalDecision, ApprovalRequest, EngineEvent};
use graft_engine::{
    CacheMode, JobId, JobSnapshot, OutputRecord, QueuePause, StepRequest, StepRun, StorageCleared,
    StorageState,
};
use graft_graph::{
    Applied, ChangesSince, CheckLevel, Diagnostics, EditChanges, GraphDoc, GraphPart, GraphQuery,
    Hold, Origin, Revision, RunPath, SubgraphAbout, Transaction, Undone, Unproven,
};
use graft_registry::{ModelEntry, ModelQuery, NodeQuery, NodeSummary};
use graft_types::{FrameId, NodeId, NodeSpec, NodeTypeRef, PortName};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(
    Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct DocId(pub String);

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DocSource {
    Path {
        path: PathBuf,
    },
    New {
        title: String,
    },
    Json {
        graph: GraphDoc,
    },
    /// Restore the graph embedded in a Graft PNG.
    Png {
        path: PathBuf,
    },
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
    Doc {
        doc: DocId,
    },
    Graph {
        graph: GraphDoc,
        /// The folder of the file it was read from: files the workflow names beside it are there. None: it is of no file.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        dir: Option<PathBuf>,
    },
    Recipe {
        slug: String,
    },
}

impl GraphSource {
    /// A workflow that is of no file.
    pub fn graph(graph: GraphDoc) -> Self {
        Self::Graph { graph, dir: None }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "kind", content = "nodes", rename_all = "snake_case")]
pub enum RunTargets {
    #[default]
    AllOutputs,
    /// Nodes by their paths; `node:port` is a preview of what the port gives, nothing is saved for it (since 0.1.6).
    Nodes(Vec<String>),
    Interface,
}

impl RunTargets {
    /// Whether a port is among them, which a Graft before 0.1.6 does not know.
    pub fn has_ports(&self) -> bool {
        matches!(self, Self::Nodes(all) if all.iter().any(|t| t.contains(':')))
    }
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
    /// Queue N runs (1 to [`MAX_RUN_COUNT`]): each run draws its own random seeds, increment seeds
    /// advance by one per run, fixed seeds stay.
    #[serde(default = "one")]
    pub count: u32,
    #[serde(default)]
    pub priority: i32,
    /// Consent from the user's own CLI invocation (`graft run --approve`). Honoured only when
    /// `origin` is `Cli`; never persisted (see `approvals.rs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<crate::ApprovalGrant>,
    #[serde(default)]
    pub cache: CacheMode,
    /// What the run must not do: a test run of an agent sends and saves nothing. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Hold::is_none")]
    pub hold: Hold,
    /// Runs with other values, which leave the workflow as it is. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "crate::ValueSets::is_none")]
    pub values: crate::ValueSets,
    pub origin: Origin,
}

fn one() -> u32 {
    1
}

pub use graft_graph::MAX_RUN_COUNT;

/// What `check` looks at, and how far.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CheckRequest {
    pub source: GraphSource,
    /// Up to this level; every level when left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<CheckLevel>,
    /// The run that is judged.
    #[serde(default)]
    pub targets: RunTargets,
    #[serde(default, skip_serializing_if = "Hold::is_none")]
    pub hold: Hold,
}

/// What `check` found.
#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CheckReport {
    /// Each with its `id`.
    pub problems: Diagnostics,
    /// From the level `execution` on.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<RunPath>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unproven: Vec<Unproven>,
}

/// What a call is refused with that the Graft at the other end does not know yet.
pub const OLDER_GRAFT: &str = "the running Graft is older than this command: restart it";

/// The call is in the protocol, but this build does not do it.
pub fn not_built(what: &str) -> CoreError {
    CoreError::Other {
        message: format!("{what} is not built in this version of Graft"),
    }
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
    /// The library of assets refused; nothing was changed.
    #[error(transparent)]
    Asset {
        #[from]
        problem: graft_types::AssetError,
    },
    #[error("io: {message}")]
    Io { message: String },
    #[error("{message}")]
    Other { message: String },
}

pub type Result<T, E = CoreError> = std::result::Result<T, E>;

/// What a person thinks of an output. It changes no file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputMark {
    Keep,
    Reject,
}

/// Which outputs `list_outputs` gives, by their mark.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MarkFilter {
    Keep,
    Reject,
    Unmarked,
}

impl MarkFilter {
    pub fn takes(self, mark: Option<OutputMark>) -> bool {
        match self {
            Self::Keep => mark == Some(OutputMark::Keep),
            Self::Reject => mark == Some(OutputMark::Reject),
            Self::Unmarked => mark.is_none(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputQuery {
    /// Every output when left out.
    pub mark: Option<MarkFilter>,
    /// At most so many, the newest (1 to [`Self::MOST`]).
    pub limit: u32,
    /// Words of the file's name or of its workflow's title. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query: Option<String>,
    /// How many of the newest to pass over. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "no_offset")]
    pub offset: u32,
}

fn no_offset(n: &u32) -> bool {
    *n == 0
}

impl OutputQuery {
    pub const MOST: u32 = 500;
}

impl Default for OutputQuery {
    fn default() -> Self {
        Self {
            mark: None,
            limit: 50,
            query: None,
            offset: 0,
        }
    }
}

/// A file Graft saved.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ListedOutput {
    pub path: PathBuf,
    pub bytes: u64,
    /// When it was written (RFC 3339, UTC).
    pub modified: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mark: Option<OutputMark>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputsPage {
    /// The newest first.
    pub outputs: Vec<ListedOutput>,
    /// How many fit the question, also those past the limit.
    pub total: usize,
    pub kept: usize,
    pub rejected: usize,
    pub unmarked: usize,
}

/// What `clear_storage` clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum StoragePart {
    /// The session's temporary files nothing uses (old previews).
    Temp,
    /// The disk cache.
    Cache,
}

/// What `queue` does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QueueAction {
    /// Only tells.
    Status,
    /// The runs that go end, no other starts.
    Pause,
    /// Ends the pause somebody made. An agent cannot end the person's.
    Resume,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct QueueStatus {
    /// Why no run starts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<QueuePause>,
    pub running: u32,
    pub waiting: u32,
}

/// The cards of a workflow as its window draws them, by scope (`root` or a subgraph's id) and node.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CardViews(pub BTreeMap<String, ScopeView>);

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ScopeView {
    #[serde(default)]
    pub nodes: BTreeMap<NodeId, CardView>,
    /// How much taller than saved a frame is drawn, for the cards in it that grew. Empty once the arrangement changed.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub frames: BTreeMap<FrameId, f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CardView {
    /// Width and height in graph units: with its texts as they wrap, its preview and the names under its prompts. `None`:
    /// the node changed since.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size: Option<[f32; 2]>,
    /// How much lower than its saved place it is drawn, because a card above it grew; 0 once the arrangement changed.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub down: f32,
    /// The file of the picture it shows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture: Option<PathBuf>,
}

fn is_zero(n: &f32) -> bool {
    *n == 0.0
}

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
    async fn edit_graph(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied>;
    /// Change the session selection (outside the document and outside undo). Agents use it to point
    /// the user at what they changed; every client sees `selection_changed`.
    async fn set_selection(
        &self,
        doc: DocId,
        op: graft_graph::SelectOp,
        origin: Origin,
    ) -> Result<graft_graph::Selection>;
    async fn undo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>>;
    async fn redo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>>;
    async fn validate(&self, src: GraphSource) -> Result<Diagnostics>;
    async fn run(&self, req: RunRequest) -> Result<Vec<JobId>>;
    async fn cancel(&self, job: JobId) -> Result<()>;
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot>;
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>>;
    /// The files Graft saved in the outputs folder and the other folders of the Outputs panel, newest first.
    async fn list_outputs(&self, q: OutputQuery) -> Result<OutputsPage>;
    /// Marks saved outputs as Keep or Reject, or takes the mark away (`None`). No file changes and none is deleted.
    async fn mark_outputs(&self, paths: Vec<PathBuf>, mark: Option<OutputMark>) -> Result<()>;
    /// The temporary files and the disk cache with their limits, the free space, and whether the queue waits for it.
    async fn storage(&self) -> Result<StorageState>;
    /// Deletes the temporary files nothing uses, or empties the disk cache. Saved outputs are never touched.
    async fn clear_storage(&self, part: StoragePart) -> Result<StorageCleared>;
    /// Whether runs write a details file (the manifest) beside each output; `set`: from the next run on. The config file
    /// is the caller's to write. Added in 0.1.6.
    async fn details_files(&self, set: Option<bool>) -> Result<bool>;
    /// The queue: how many runs go and wait, and its pause. `origin`: who asks.
    async fn queue(&self, action: QueueAction, origin: Origin) -> Result<QueueStatus>;
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>>;
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>>;
    /// The variables' names (Preferences > Variables), whether each is a secret and is set: never a value.
    async fn list_variables(&self) -> Result<Vec<crate::VariableName>>;
    /// Raises an approval in the app and waits. Every engine first checks remembered approvals; a
    /// headless engine then checks the CLI grants of the job that raised it and otherwise denies with
    /// an explanation (policy in `approvals.rs`).
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision>;
    fn subscribe(&self) -> EventStream;

    /// Closes an open document (the caller asked about unsaved changes); the next one becomes active.
    async fn close_document(&self, doc: DocId) -> Result<()>;
    /// The document the user is looking at (the MCP default target).
    async fn set_active_document(&self, doc: DocId) -> Result<()>;
    /// "Locate" for a `file.missing` input: points it at `file` (stored next to a saved document).
    async fn locate_file(
        &self,
        doc: DocId,
        target: crate::FileTarget,
        file: PathBuf,
        origin: Origin,
    ) -> Result<Applied>;
    /// "Export workflow": the document and every input file it names, as a `.zip` or a new folder.
    async fn export_workflow(&self, doc: DocId, target: PathBuf) -> Result<crate::BundleReport>;
    /// Opens a bundle (a `.zip` is unpacked into `dest` or a new folder next to it).
    async fn import_workflow(&self, bundle: PathBuf, dest: Option<PathBuf>) -> Result<DocId>;

    // Declared model downloads (contract: core-api.md §8).

    /// Every model the loaded plugins declare, with its install state and download plan.
    async fn list_declared_models(&self) -> Result<Vec<crate::DeclaredModelInfo>>;
    /// The model library: a card for each model a person may look for, with its versions, what fits this machine, the parts
    /// its workflow needs, what is installed and its licence in plain words.
    async fn list_model_cards(&self) -> Result<Vec<crate::ModelCardInfo>>;
    /// The models on this PC (contract: core-api.md §8c): size, last use, the workflows that name them, copies with the
    /// same content, and what can be brought back from the trash.
    async fn installed_models(&self) -> Result<crate::InstalledModels>;
    /// Moves model files to the system's trash. Files of folders Graft only reads, or shares with ComfyUI, stay; a
    /// request that is not the app's own asks the user first.
    async fn trash_models(&self, req: crate::TrashModels) -> Result<crate::TrashReport>;
    /// Brings back what one `trash_models` moved, by the id of its `TrashedModels`.
    async fn restore_models(&self, id: String) -> Result<crate::TrashedModels>;
    /// Downloads declared models after the user's consent (size, source and licence shown first);
    /// waits until they are installed. Progress streams as `EngineEvent::ModelDownload`.
    async fn download_models(
        &self,
        req: crate::ModelDownloadRequest,
    ) -> Result<crate::ModelDownloadReport>;
    /// Stops a running download; what arrived is kept and the next download resumes it.
    async fn cancel_model_download(&self, plugin: String, model: String) -> Result<bool>;

    // Preparing a workflow (contract: core-api.md §8b).

    /// What a workflow still needs before it can run. Changes and downloads nothing.
    async fn prepare_plan(&self, req: crate::PrepareRequest) -> Result<crate::PreparePlan>;
    /// Asks the user once for everything, then downloads it in the background and fills the inputs in. Returns when the
    /// work has begun; [`EngineEvent::Preparation`] tells how it goes.
    async fn prepare(&self, req: crate::PrepareRequest) -> Result<crate::Preparation>;
    /// Pause, Resume (also Retry) or Cancel.
    async fn prepare_control(
        &self,
        id: String,
        action: crate::PrepareAction,
    ) -> Result<crate::Preparation>;
    /// Every preparation this engine knows, oldest first.
    async fn list_preparations(&self) -> Result<Vec<crate::Preparation>>;

    // Plugin management (contract: core-api.md §7).

    /// Every plugin found: built-in, from the plugin folders and installed by the user.
    async fn list_plugins(&self) -> Result<Vec<crate::PluginInfo>>;
    /// Re-reads the plugin folders: rebuilds manifests whose code changed, replaces the node registry
    /// (open documents see the new specs at once) and stops the workers of changed plugins.
    async fn reload_plugins(&self, opts: crate::ReloadOptions) -> Result<crate::ReloadReport>;
    /// Installs a plugin from a git URL or a local path into the user's plugin folder.
    async fn add_plugin(&self, req: crate::AddPlugin) -> Result<crate::PluginAction>;
    /// Pulls (git) or copies again (path) an installed plugin from where it came from.
    async fn update_plugin(&self, name: String) -> Result<crate::PluginAction>;
    /// Removes a plugin installed by the user.
    async fn remove_plugin(&self, name: String) -> Result<crate::PluginAction>;

    // Git plugin sources (contract: core-api.md §7a).

    /// The tags and branches of a plugin's git repository (nothing is downloaded but the ref list).
    async fn plugin_versions(&self, source: String) -> Result<crate::PluginVersions>;
    /// What installing `source` at `version` would install (repository, version, exact commit).
    async fn resolve_plugin(&self, req: crate::ResolvePlugin) -> Result<crate::ResolvedPlugin>;
    /// What a plugin at an exact commit can do (side-effect nodes, pickle loading, network, other programs,
    /// its environment, model downloads), read from its files. Fetches the commit into the plugin store when
    /// it is not there (nothing of it runs).
    async fn plugin_capabilities(
        &self,
        req: crate::CapabilityRequest,
    ) -> Result<crate::PluginCapabilities>;
    /// Plugin versions in the store that no plugins.lock entry and no open document uses. `apply: false` only
    /// lists them; `apply: true` deletes them (the app and the command line ask the user first; any other
    /// origin goes through the approval queue).
    async fn plugin_gc(
        &self,
        apply: bool,
        origin: graft_graph::Origin,
    ) -> Result<crate::PluginGcReport>;
    /// The plugins a workflow records (`requires.plugins`) that are missing or installed differently.
    async fn check_plugins(&self, graph: GraphSource) -> Result<crate::PluginCheck>;
    /// Installs what `check_plugins` lists, exactly as recorded (asks first, see `AddPlugin.origin`).
    async fn sync_plugins(&self, req: crate::PluginSync) -> Result<crate::SyncReport>;
    /// `export_workflow` with options (vendor the plugin sources).
    async fn export_workflow_with(
        &self,
        doc: DocId,
        target: PathBuf,
        opts: crate::ExportOptions,
    ) -> Result<crate::BundleReport>;
    /// Renames the file of a saved workflow in its folder, as its tab's Rename does (the name its tab shows): the
    /// document, saved or not, stays as it is, and the rename is no edit. Refused for a workflow without a file (its
    /// title is its name: `SetMeta`), for a shipped example and for a name no file can have. The caller asked the user
    /// first (`ApprovalKind::RenameFile`). Returns the new path.
    async fn rename_document(&self, doc: DocId, name: String) -> Result<PathBuf>;

    /// The cards of a workflow as its window drew them last; empty without a window. A node that changed since then has
    /// no size here ([`graft_graph::arrange::estimate_size`] says what it takes then).
    async fn card_views(&self, _doc: DocId) -> Result<CardViews> {
        Ok(CardViews::default())
    }

    /// The folder of the user's own templates ([`crate::templates::own`]), on this computer. Added in 0.1.6.
    fn templates_folder(&self) -> Option<PathBuf> {
        None
    }

    /// What the names of assets in a workflow become in a run: for each prompt the text and the numbered files the model
    /// gets, and what is left out and why. Queues nothing; also when the run would be refused (contract: core-api.md §11).
    /// `count`, `priority`, `approvals` and `cache` of the request do not matter.
    async fn asset_report(&self, req: RunRequest) -> Result<graft_graph::AssetReport>;

    /// One call on the user's library of assets (contract: core-api.md §11). Clients use the methods of
    /// [`assets()`](crate::AssetsExt::assets) instead.
    async fn asset_call(&self, call: graft_types::AssetCall) -> Result<graft_types::AssetReply>;

    // Large workflows and test runs (contract: core-api.md §12). Added in 0.1.6.

    /// The problems of a workflow up to a level, each with an id, and what a run of the targets would do. Runs nothing.
    async fn check(&self, req: CheckRequest) -> Result<CheckReport>;
    /// A part of an open document.
    async fn read_graph(&self, doc: DocId, query: GraphQuery) -> Result<GraphPart>;
    /// A subgraph of an open document, by its id, with every node that calls it.
    async fn describe_subgraph(&self, doc: DocId, id: String) -> Result<SubgraphAbout>;
    /// What changed since a revision.
    async fn changes_since(&self, doc: DocId, since: Revision) -> Result<ChangesSince>;
    /// What `edit_graph` would answer. The document, its history, its revision and every client stay as they are.
    async fn preview_edit(
        &self,
        doc: DocId,
        tx: Transaction,
        base: Option<Revision>,
        origin: Origin,
    ) -> Result<Applied>;
    /// What one edit changed, by its id ([`Applied::edit`]).
    async fn edit_changes(&self, doc: DocId, edit: String) -> Result<EditChanges>;
    /// Takes one edit of `origin` back as a new step, also when others came after it; what was changed since stays.
    /// `turn`: of an assistant's turn, whose edits are one undo step. `preview`: only says what would happen.
    async fn undo_edit(
        &self,
        doc: DocId,
        edit: String,
        base: Option<Revision>,
        origin: Origin,
        turn: Option<graft_graph::CoalesceKey>,
        preview: bool,
    ) -> Result<Undone>;
    /// `list_models` that can look at the folders again first, and say how well each file fits a name.
    async fn find_models(&self, req: crate::ModelFind) -> Result<Vec<crate::FoundModel>>;
    /// Looks at a model file of the user's and, with `start`, asks the user and brings it into Graft's folders.
    async fn import_model(&self, req: crate::ImportModel) -> Result<crate::ImportReport>;

    // Results, runs, memory and workflows beside each other (contract: core-api.md §12). Added in 0.1.6.

    /// Results by name, with what made them. No other file can be reached this way.
    async fn find_results(&self, req: crate::ResultFind) -> Result<Vec<crate::FoundResult>>;
    /// The runs of this session, batches in one line each.
    async fn list_runs(&self, q: crate::RunQuery) -> Result<crate::RunsPage>;
    /// Runs again, puts first or cancels runs. An agent does nothing to runs of the user without their yes.
    async fn control_runs(&self, req: crate::RunsControl) -> Result<crate::RunsChanged>;
    /// What a run wrote to the log, at most `lines` lines; kept for the newest runs.
    async fn run_log(&self, job: JobId, lines: u32) -> Result<crate::RunLog>;
    /// What memory and disks hold; frees what `req` names. What runs now is never touched.
    async fn memory(&self, req: crate::MemoryAsk) -> Result<crate::MemoryReport>;
    /// Opens a workflow file, also one of ComfyUI, which only the app can read.
    async fn open_workflow(&self, path: PathBuf) -> Result<crate::OpenedFile>;
    /// A copy of an open document as a new one, unsaved, with its files named in full.
    async fn copy_document(&self, doc: DocId) -> Result<DocId>;
    async fn compare_document(
        &self,
        doc: DocId,
        with: crate::CompareWith,
    ) -> Result<crate::Compared>;
    /// The files of the workflows folder, the newest first.
    async fn list_workflows(&self) -> Result<Vec<crate::SavedWorkflow>>;
    /// Closes a document as [`Self::close_document`] does, but keeps its unsaved changes for the next start.
    async fn put_away(&self, doc: DocId) -> Result<crate::PutAway>;
}

/// Runs the steps of the assistant (contract: core-api.md §8a). [`LocalEngine`](crate::LocalEngine) runs them with the
/// model; a test of the chat stands in for it with the events of a script ([`StepRun::scripted`]). Only for callers in
/// the engine's own process: it is no part of [`EngineApi`], so no agent and no command line can reach it.
pub trait StepRunner: Send + Sync {
    /// Starts at once and reports through the [`StepRun`]; a step that cannot start ends in `Failed`.
    fn run_step(&self, req: StepRequest) -> StepRun;
}

/// A node type written in full (`graft.core@1.0/Sampler`) or by a unique short id (`Sampler`, or one the node had
/// before), as
/// `graft nodes describe` and MCP `describe_node` take it.
pub async fn resolve_node_type(
    api: &dyn EngineApi,
    text: &str,
) -> std::result::Result<NodeTypeRef, String> {
    if text.contains('/') {
        return text.parse();
    }
    let q = NodeQuery {
        query: text.to_owned(),
        limit: Some(1000),
        ..NodeQuery::default()
    };
    let found: Vec<(String, Vec<String>)> = api
        .search_nodes(q)
        .await
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|n| (n.ty, n.aliases))
        .collect();
    let id = |t: &String| t.rsplit('/').next().unwrap_or_default().to_owned();
    let mut same: Vec<_> = found.iter().filter(|(t, _)| id(t) == text).collect();
    if same.is_empty() {
        same = found
            .iter()
            .filter(|(t, aliases)| {
                id(t).eq_ignore_ascii_case(text) || aliases.iter().any(|a| a == text)
            })
            .collect();
    }
    match same.as_slice() {
        [(one, _)] => one.parse(),
        [] => Err(format!("no node type is called {text:?}")),
        many => Err(format!(
            "{text:?} names several node types: {}",
            many.iter()
                .map(|(t, _)| t.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

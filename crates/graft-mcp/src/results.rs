//! What each tool answers, as types. An agent reads these fields, so `tools/freeze.py` holds their schemas to the promise
//! of 0.1.x: fields are added, never taken away. `tests/agent.rs` compares them with real answers.

use graft_core::{
    ApprovalKind, CoreError, DeclaredModelInfo, DocId, DocInfo, Fit, FoundModel, ImportFolder,
    ImportFound, ImportReport, InstalledModels, JobId, JobSnapshot, JobStatus, MemoryReport,
    ModelCardInfo, ModelDefaults, ModelDownloadReport, ModelEntry, ModelMatch, NodeRunState,
    NodeSummary, OutputKind, OutputRecord, PluginCapabilities, PluginCheck, PluginGcReport,
    PluginInfo, PluginVersions, Preparation, PreparePlan, ReloadReport, ResolvedPlugin, RunLog,
    RunRef, RunsChanged, RunsPage, SavedWorkflow, SyncReport, TrashReport, VariableName,
    graph::{
        ChangeSet, ChangesSince, CutLink, Diagnostic, Diagnostics, EditChanges, EditSummary,
        Fitting, GraphDoc, HeldNode, InputValue, Kept, NotRun, ProblemSummary, Revision, RunPath,
        ScopePlace, Selection, SubgraphAbout, Transaction, Unproven, arrange::look::Arrangement,
    },
    templates::Hit,
    types::{ArchId, LicenseInfo, ModelKind, NodeId, NodeSpec, PortName, Sha256},
};
use serde::Serialize;
use serde_json::{Map, Value};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(Serialize, schemars::JsonSchema)]
pub struct NodeHit {
    pub r#type: String,
    pub title: String,
    pub category: String,
    pub description: String,
    pub signature: String,
}

impl From<NodeSummary> for NodeHit {
    fn from(n: NodeSummary) -> Self {
        Self {
            r#type: n.ty.to_string(),
            title: n.title,
            category: n.category,
            description: n.description,
            signature: n.signature,
        }
    }
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct NodeDescription {
    #[serde(flatten)]
    pub spec: NodeSpec,
    pub r#type: String,
    /// An `add_node` op with the default inputs.
    pub add_node: Value,
    /// The inputs the op still needs, each with a placeholder.
    #[serde(skip_serializing_if = "Map::is_empty")]
    pub needs: Map<String, Value>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Opened {
    pub doc: DocId,
    /// Of a ComfyUI workflow: what could not be taken over.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub left_out: Vec<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct TemplateRow {
    /// What `open_template` takes.
    pub name: String,
    pub title: String,
    pub description: String,
    pub tags: Vec<String>,
    /// The models it loads: kind, and the architecture when it names one.
    pub models: Vec<String>,
    /// The user made it; absent for one that comes with Graft.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub yours: bool,
}

impl From<Hit<'_>> for TemplateRow {
    fn from(hit: Hit) -> Self {
        let (name, title, description, tags, models) = match hit {
            Hit::Shipped(t) => (t.name.clone(), &t.title, &t.description, &t.tags, &t.models),
            Hit::Own(t) => (t.name(), &t.title, &t.description, &t.tags, &t.models),
        };
        let models = models.iter().map(|m| match &m.arch {
            Some(arch) => format!("{} ({arch})", m.kind),
            None => m.kind.clone(),
        });
        Self {
            name,
            title: title.clone(),
            description: description.clone(),
            tags: tags.clone(),
            models: models.collect(),
            yours: matches!(hit, Hit::Own(_)),
        }
    }
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct GraphAnswer {
    pub doc: DocId,
    pub revision: Revision,
    pub graph: GraphView,
    /// With `include_layout`: for each graph of the document where its nodes and frames are, with the sizes of the cards as
    /// the user sees them, and what is wrong with that.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub arrangement: Vec<Arrangement>,
    /// Of a part: the links between its nodes and those left out.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cut: Vec<CutLink>,
    /// Of a part: where the subgraphs it shows are called.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub scopes: Vec<ScopePlace>,
    /// With `values`: the value of every input by scope and node, and where it comes from.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, BTreeMap<NodeId, BTreeMap<PortName, InputValue>>>,
}

/// `get_graph` with `as: "lines"`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct GraphLines {
    pub doc: DocId,
    pub revision: Revision,
    /// One line per node: its id, type, title and mode, the inputs that are not at their default, and `?` for one that
    /// needs something; the nodes of a subgraph under a line with its id, title and calls.
    pub lines: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub arrangement: Vec<Arrangement>,
}

/// `get_graph` with `since`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct SinceAnswer {
    pub doc: DocId,
    #[serde(flatten)]
    pub since: ChangesSince,
}

/// `get_graph` with `edit`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct EditAnswer {
    pub doc: DocId,
    #[serde(flatten)]
    pub edit: EditChanges,
}

/// The document, without its layout unless that was asked for.
#[derive(Serialize, schemars::JsonSchema)]
pub struct GraphView {
    #[serde(flatten)]
    pub graph: GraphDoc,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub named_wires: Vec<NamedWire>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub frame_modes: Vec<FrameState>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct NamedWire {
    pub scope: String,
    pub name: String,
    pub sets: Vec<String>,
    pub gets: Vec<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct FrameState {
    pub scope: String,
    pub frame: String,
    pub title: String,
    /// `bypassed` or `muted`.
    pub mode: Value,
    pub nodes: Vec<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Edited {
    pub doc: DocId,
    pub revision: Revision,
    pub id_map: BTreeMap<String, String>,
    pub changes: ChangeSet,
    pub diagnostics: Vec<Diagnostic>,
    /// For each Sampler this edit wired a model into: the steps, CFG, sampler and scheduler that fit that model, and
    /// in `ops` the `set_input` edits that would give them (for inputs that are unset or hold what fitted the model
    /// before). The edit itself sets none of them: send `ops` (or your own values) as the next edit.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub fitting: Vec<Fitting>,
    /// What each name of an asset in the workflow becomes in a run ("@mira in n_pos: Picture 1 to 3"), and every "@word"
    /// of the edit that stayed text.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<String>,
    /// `false` for a preview: nothing was changed, and `revision` is still the one before.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub applied: Option<bool>,
    /// The edit's id, for `undo` and `get_graph`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<EditSummary>,
    /// Of an undo: what was changed since and stays.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub kept: Vec<Kept>,
}

/// What `tidy_workflow` did.
#[derive(Serialize, schemars::JsonSchema)]
pub struct Tidied {
    pub doc: DocId,
    pub revision: Revision,
    /// How many nodes changed place.
    pub moved: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub stages: Vec<graft_core::graph::arrange::Laid>,
    /// Asked to move but locked: they stayed where they were.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub locked: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub locked_frames: Vec<String>,
    /// The tab's new name: the title of a workflow with no file, set in the same step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// A saved workflow's file under its new name (not in Undo).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub renamed: Option<std::path::PathBuf>,
    /// Why the file was not renamed: the user said no.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub not_renamed: Option<String>,
    /// Every frame that was added, moved, fitted, changed or removed, and those that had a reason to stay.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub frames: Vec<graft_core::graph::arrange::FrameChange>,
    /// How it is arranged now; `issues` is empty when it is tidy.
    pub arrangement: Arrangement,
}

/// What `view_workflow` shows; the picture is the image block after it.
#[derive(Serialize, schemars::JsonSchema)]
pub struct Viewed {
    pub doc: DocId,
    pub revision: Revision,
    pub scope: String,
    /// The part of the canvas in the picture: x, y, width, height in graph units.
    pub shows: [f32; 4],
    /// The picture's width and height in pixels.
    pub size: [u32; 2],
    pub issues: Vec<graft_core::graph::arrange::look::Issue>,
    /// Issues beyond those listed.
    pub more_issues: usize,
    /// Nodes that show a result or a picture of the user's that this program was not shown: left blank.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub blank: Vec<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Selected {
    pub selection: Selection,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Validated {
    pub ok: bool,
    pub diagnostics: Diagnostics,
    /// What each name of an asset in the workflow becomes in a run.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub assets: Vec<String>,
    /// The problems in groups, all of them, also when `diagnostics` lists only some.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary: Option<ProblemSummary>,
    /// What a run of the targets would do.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<RunPath>,
    /// What only a run can show.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub unproven: Vec<Unproven>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Saved {
    pub path: PathBuf,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Closed {
    pub closed: DocId,
    /// It had unsaved changes: Graft keeps them and offers them at its next start.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub kept: bool,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Activated {
    pub active: DocId,
}

/// `run`: the ids alone, or with `wait` how the jobs ended as well.
#[derive(Serialize, schemars::JsonSchema)]
pub struct RunAnswer {
    pub job_ids: Vec<JobId>,
    /// Several runs by one name, for `queue`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch: Option<RunRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub status: Option<JobStatus>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub jobs: Option<Vec<JobSnapshot>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<ApprovalNote>,
    /// The nodes the run did not perform because of `hold`, over all its jobs.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<HeldNode>,
}

/// `job_status` with `brief`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct JobBrief {
    pub job: JobId,
    pub status: JobStatus,
    /// The first thing that went wrong.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<BriefError>,
    /// Every node that failed, with its own words.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub failed: Vec<NotRun>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<HeldNode>,
    /// The nodes that did not run because of a failed or a held one.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skipped: Vec<String>,
    /// While it runs: the node, and how many of all are done.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub running: Option<BriefProgress>,
    /// Why it waits.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub paused: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub outputs: Vec<BriefOutput>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<ApprovalNote>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub timed_out: bool,
}

/// An error without the program's own trace: `job_status` without `brief` has it.
#[derive(Serialize, schemars::JsonSchema)]
pub struct BriefError {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    pub kind: String,
    pub message: String,
    /// An edit that helps, for `edit_graph`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fix: Option<Transaction>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct BriefProgress {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    pub done: usize,
    pub of: usize,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct BriefOutput {
    pub node: String,
    pub port: String,
    pub path: PathBuf,
}

impl JobBrief {
    pub fn new(s: &JobSnapshot, approvals: &[ApprovalNote], timed_out: bool) -> Self {
        let failed = s.nodes.iter().filter_map(|(node, state)| match state {
            NodeRunState::Failed { message } => Some(NotRun {
                node: node.clone(),
                why: message.clone(),
            }),
            _ => None,
        });
        let skipped = s.nodes.iter().filter(|(node, state)| {
            **state == NodeRunState::Skipped && !s.held.iter().any(|h| h.node == **node)
        });
        let done = |state: &&NodeRunState| {
            matches!(state, NodeRunState::Done { .. } | NodeRunState::Cached)
        };
        let goes = matches!(s.status, JobStatus::Running | JobStatus::Compiling);
        Self {
            job: s.job.clone(),
            status: s.status,
            error: s.error.as_ref().map(|e| BriefError {
                node: e.node.clone(),
                kind: e.kind.clone(),
                message: e.message.clone(),
                fix: e.fix.clone(),
            }),
            failed: failed.collect(),
            held: s.held.clone(),
            skipped: skipped.map(|(node, _)| node.clone()).collect(),
            running: goes.then(|| BriefProgress {
                node: s.current.clone(),
                done: s.nodes.values().filter(done).count(),
                of: s.nodes.len(),
            }),
            paused: s.paused.clone(),
            outputs: s
                .outputs
                .iter()
                .map(|o| BriefOutput {
                    node: o.node.clone(),
                    port: o.port.clone(),
                    path: o.path.clone(),
                })
                .collect(),
            approvals: approvals.to_vec(),
            timed_out,
        }
    }
}

/// What became of a question to the user while a run was waited for.
#[derive(Clone, Serialize, schemars::JsonSchema)]
pub struct ApprovalNote {
    pub id: String,
    pub kind: ApprovalKind,
    pub summary: String,
    /// `requested`, `approved` or `denied`.
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct JobAnswer {
    #[serde(flatten)]
    pub job: JobSnapshot,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<ApprovalNote>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub timed_out: bool,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Nothing {}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Outputs {
    pub job_id: JobId,
    pub max_side: u32,
    pub outputs: Vec<Output>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Marked {
    pub marked: usize,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Output {
    pub node: String,
    pub port: String,
    pub index: u32,
    pub kind: OutputKind,
    pub path: PathBuf,
    pub manifest: PathBuf,
    pub mime: String,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub duration_ms: Option<u64>,
    /// Which of the image blocks after this text is its picture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub image_block: Option<usize>,
    /// Why it has no picture.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thumbnail: Option<String>,
    /// The preview is no longer kept: it made room for newer ones, and nothing is at `path`.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub removed: bool,
}

impl From<&OutputRecord> for Output {
    fn from(o: &OutputRecord) -> Self {
        Self {
            node: o.node.clone(),
            port: o.port.clone(),
            index: o.index,
            kind: o.kind,
            path: o.path.clone(),
            manifest: graft_core::records::present(&o.manifest),
            mime: o.mime.clone(),
            bytes: o.bytes,
            text: o.text.clone(),
            width: o.width,
            height: o.height,
            duration_ms: o.duration_ms,
            removed: o.removed,
            image_block: None,
            thumbnail: None,
        }
    }
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct ModelRow {
    pub name: String,
    pub kind: ModelKind,
    pub arch: Option<ArchId>,
    pub prediction: Option<String>,
    pub dtype: Option<String>,
    pub adapter: Option<String>,
    pub unsupported: Option<String>,
    pub size: u64,
    pub sha256: Option<Sha256>,
    pub folder: bool,
    pub path: PathBuf,
    /// With `resolve`: how sure it is that this is the file.
    #[serde(rename = "match", skip_serializing_if = "Option::is_none")]
    pub fits: Option<ModelMatch>,
    /// Told when one file is left of the search.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub trigger_words: Vec<String>,
    /// The settings its files recommend; as `trigger_words`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defaults: Option<ModelDefaults>,
}

impl From<FoundModel> for ModelRow {
    fn from(m: FoundModel) -> Self {
        Self {
            fits: m.fits,
            trigger_words: m.trigger_words,
            defaults: m.defaults,
            ..m.model.into()
        }
    }
}

/// `import_model`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct ImportAnswer {
    pub found: ImportFound,
    pub folders: Vec<ImportFolder>,
    /// The same file, when it is here already.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub same: Vec<ModelRow>,
    /// The name it gets; a free one when `taken`.
    pub name: String,
    /// The name the folder has already.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taken: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// After `start`: its row of `list_models`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelRow>,
    /// After `start`, while a long copy goes on: its id in `list_downloads`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preparation: Option<String>,
}

impl From<ImportReport> for ImportAnswer {
    fn from(r: ImportReport) -> Self {
        Self {
            found: r.found,
            folders: r.folders,
            same: r.same.into_iter().map(ModelRow::from).collect(),
            name: r.name,
            taken: r.taken,
            note: r.note,
            model: r.model.map(ModelRow::from),
            preparation: r.preparation,
        }
    }
}

impl From<ModelEntry> for ModelRow {
    fn from(m: ModelEntry) -> Self {
        Self {
            folder: m.is_folder(),
            name: m.name,
            kind: m.detected.kind,
            arch: m.detected.arch,
            prediction: m.detected.prediction,
            dtype: m.detected.dtype,
            adapter: m.detected.adapter,
            unsupported: m.detected.unsupported,
            size: m.size,
            sha256: m.sha256,
            path: m.path,
            fits: None,
            trigger_words: Vec::new(),
            defaults: None,
        }
    }
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct DeclaredModelRow {
    pub plugin: String,
    pub model: String,
    pub title: String,
    pub kind: ModelKind,
    pub arch: Option<ArchId>,
    pub folder: bool,
    pub required: bool,
    /// The name it has in `list_models` once it is installed.
    pub name: String,
    pub sha256: Sha256,
    pub installed: bool,
    pub downloading: bool,
    pub size: u64,
    pub left_to_download: u64,
    pub source: String,
    pub page: Option<String>,
    pub license: Option<LicenseInfo>,
    pub gated: bool,
    /// The model of the library it is a version or an extra of.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
}

impl From<DeclaredModelInfo> for DeclaredModelRow {
    fn from(m: DeclaredModelInfo) -> Self {
        Self {
            plugin: m.plugin,
            model: m.model.id,
            title: m.model.title,
            kind: m.model.kind,
            arch: m.model.arch,
            folder: m.model.folder,
            required: m.model.required,
            name: m.name,
            sha256: m.digest,
            installed: m.installed.is_some(),
            downloading: m.downloading,
            size: m.plan.total_bytes,
            left_to_download: m.plan.download_bytes,
            source: m.plan.source,
            page: m.plan.page,
            license: m.model.license,
            gated: m.model.gated,
            card: m.card,
        }
    }
}

/// A model of the library, as short as a choice between them needs it: with the version for this PC only.
#[derive(Serialize, schemars::JsonSchema)]
pub struct ModelCardRow {
    pub plugin: String,
    /// What `list_declared_models` calls `card`.
    pub card: String,
    pub title: String,
    pub maker: String,
    pub section: String,
    pub summary: String,
    pub tags: Vec<String>,
    /// One of the first choices.
    pub pick: bool,
    /// The version for this PC, and its models for `prepare_workflow` (`instead`).
    pub version: String,
    pub models: Vec<String>,
    pub fit: Fit,
    /// Still to download, with everything its workflow needs.
    pub left_to_download: u64,
    /// Its workflow runs with what is here.
    pub ready: bool,
    pub needs_token: bool,
    /// What its licence allows, in one sentence.
    pub license: Option<String>,
    /// For `open_template`.
    pub template: Option<String>,
}

impl ModelCardRow {
    /// None for a card without a version.
    pub fn new(c: ModelCardInfo) -> Option<Self> {
        let version = c.versions.into_iter().nth(c.recommended)?;
        Some(Self {
            plugin: c.plugin,
            card: c.id,
            title: c.title,
            maker: c.maker,
            section: c.section,
            summary: c.summary,
            tags: c.tags,
            pick: c.pick,
            version: version.label,
            models: version.models.into_iter().map(|m| m.model).collect(),
            fit: version.fit,
            left_to_download: version.download_bytes,
            ready: c.ready,
            needs_token: c.needs_token,
            license: c.license.map(|l| l.sentence().to_owned()),
            template: version.template,
        })
    }
}

/// A model file on this PC.
#[derive(Serialize, schemars::JsonSchema)]
pub struct InstalledRow {
    /// As in `list_models`.
    pub name: String,
    pub title: String,
    pub kind: String,
    pub size: u64,
    /// The cards of the library it is a part of here.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cards: Vec<String>,
    /// Days since a run used it; none: not since `recorded_days` ago.
    pub unused_days: Option<u64>,
    /// The titles of the workflows that use it.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub used_by: Vec<String>,
    /// An open workflow or a run that goes or waits uses it.
    pub in_use: bool,
    /// Why it cannot go to the trash.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub kept: Option<&'static str>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct InTrash {
    /// For `restore`.
    pub id: String,
    pub title: String,
    pub size: u64,
}

/// `installed_models`.
#[derive(Serialize, schemars::JsonSchema)]
pub struct InstalledAnswer {
    pub files: Vec<InstalledRow>,
    /// The names of files with the same content.
    pub copies: Vec<Vec<String>>,
    /// Files whose content is not known yet: more copies may be found.
    pub not_compared: usize,
    pub size: u64,
    pub free: Option<u64>,
    /// For how long Graft has kept the times of use.
    pub recorded_days: u64,
    pub in_trash: Vec<InTrash>,
    /// What this call moved, and what stayed and why.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report: Option<TrashReport>,
}

impl InstalledAnswer {
    pub fn new(all: InstalledModels, unused: Option<u32>, report: Option<TrashReport>) -> Self {
        const DAY: u64 = 86_400_000;
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let now = now.map_or(0, |d| d.as_millis() as u64);
        let shown = |at: &usize| {
            unused.is_none_or(|days| {
                let before = now.saturating_sub(u64::from(days) * DAY);
                all.unused_since(&[*at], before)
            })
        };
        let row = |at: usize| {
            let f = &all.files[at];
            let cards = all.models.iter().filter(|m| m.files().any(|o| o == at));
            InstalledRow {
                name: f.name.clone(),
                title: f.title.clone(),
                kind: f.kind.clone(),
                size: f.bytes,
                cards: cards.map(|m| m.card.clone()).collect(),
                unused_days: f.last_used_ms.map(|at| now.saturating_sub(at) / DAY),
                used_by: f.used_by.iter().map(|u| u.title.clone()).collect(),
                in_use: f.in_run || f.used_by.iter().any(|u| u.doc.is_some()),
                kept: f.kept.map(|k| k.why()),
            }
        };
        let same = all.same.iter().map(|s| &s.files);
        Self {
            files: (0..all.files.len()).filter(shown).map(row).collect(),
            copies: same
                .map(|s| s.iter().map(|at| all.files[*at].name.clone()).collect())
                .collect(),
            not_compared: all.hashing.files_left,
            size: all.bytes,
            free: all.free_bytes,
            recorded_days: now.saturating_sub(all.since_ms) / DAY,
            in_trash: (all.trash.into_iter())
                .map(|t| InTrash {
                    id: t.id,
                    title: t.title,
                    size: t.bytes,
                })
                .collect(),
            report,
        }
    }
}

/// `prepare_workflow`: what is missing, or how far the work is.
#[derive(Serialize, schemars::JsonSchema)]
pub struct Prepared {
    /// What the workflow needs, as it was when this was asked; nothing is downloaded for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub plan: Option<PreparePlan>,
    /// The work: begun with `start`, or the one `id` names.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub preparation: Option<Preparation>,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Capabilities {
    pub resolved: ResolvedPlugin,
    pub capabilities: PluginCapabilities,
}

#[derive(Serialize, schemars::JsonSchema)]
pub struct Installed {
    pub resolved: ResolvedPlugin,
    pub installed: Option<PluginInfo>,
    pub report: ReloadReport,
}

fn schema<T: schemars::JsonSchema>() -> Value {
    let schema = schemars::generate::SchemaSettings::draft2020_12()
        .for_serialize()
        .into_generator()
        .into_root_schema_for::<T>();
    let mut schema = schema.to_value();
    type_fields(&mut schema);
    schema
}

/// As [`crate::reply::type_key`] does with the answers.
fn type_fields(schema: &mut Value) {
    match schema {
        Value::Object(o) => {
            if let Some(Value::Object(fields)) = o.get_mut("properties")
                && !fields.contains_key("type")
                && let Some(ty) = fields.remove("ty")
            {
                fields.insert("type".into(), ty);
                for name in o
                    .get_mut("required")
                    .and_then(Value::as_array_mut)
                    .into_iter()
                    .flatten()
                {
                    if name == "ty" {
                        *name = "type".into();
                    }
                }
            }
            o.values_mut().for_each(type_fields);
        }
        Value::Array(a) => a.iter_mut().for_each(type_fields),
        _ => {}
    }
}

/// Tool → the schema of its answer, and for an argument that changes the form `tool argument`; `error` → that of the second
/// block of a refusal.
pub fn schemas() -> BTreeMap<&'static str, Value> {
    BTreeMap::from([
        ("search_nodes", schema::<Vec<NodeHit>>()),
        ("describe_node", schema::<NodeDescription>()),
        ("describe_node @sub", schema::<SubgraphAbout>()),
        ("list_documents", schema::<Vec<DocInfo>>()),
        ("list_documents saved", schema::<Vec<SavedWorkflow>>()),
        ("open_graph", schema::<Opened>()),
        ("list_templates", schema::<Vec<TemplateRow>>()),
        ("open_template", schema::<Opened>()),
        ("get_graph", schema::<GraphAnswer>()),
        ("get_graph lines", schema::<GraphLines>()),
        ("get_graph since", schema::<SinceAnswer>()),
        ("get_graph edit", schema::<EditAnswer>()),
        ("get_graph text", schema::<crate::texts::TextPage>()),
        (
            "get_graph against",
            schema::<crate::workflows::AgainstAnswer>(),
        ),
        ("edit_graph", schema::<Edited>()),
        ("tidy_workflow", schema::<Tidied>()),
        ("view_workflow", schema::<Viewed>()),
        ("set_selection", schema::<Selected>()),
        ("validate_graph", schema::<Validated>()),
        ("save_graph", schema::<Saved>()),
        ("run", schema::<RunAnswer>()),
        ("job_status", schema::<JobAnswer>()),
        ("job_status brief", schema::<JobBrief>()),
        ("job_status log", schema::<RunLog>()),
        ("cancel_job", schema::<Nothing>()),
        ("queue", schema::<graft_core::QueueStatus>()),
        ("queue list", schema::<RunsPage>()),
        // Also of first and cancel.
        ("queue retry", schema::<RunsChanged>()),
        ("view_result", schema::<crate::look::ViewedResults>()),
        ("memory", schema::<MemoryReport>()),
        ("get_outputs", schema::<Outputs>()),
        // Words, a line for each asset between marks.
        ("list_assets", schema::<String>()),
        ("edit_asset", schema::<String>()),
        ("list_outputs", schema::<graft_core::OutputsPage>()),
        ("mark_outputs", schema::<Marked>()),
        ("close_document", schema::<Closed>()),
        ("set_active_document", schema::<Activated>()),
        ("export_workflow", schema::<graft_core::BundleReport>()),
        ("list_plugins", schema::<Vec<PluginInfo>>()),
        ("reload_plugins", schema::<ReloadReport>()),
        ("plugin_versions", schema::<PluginVersions>()),
        ("plugin_capabilities", schema::<Capabilities>()),
        ("plugin_gc", schema::<PluginGcReport>()),
        ("check_plugins", schema::<PluginCheck>()),
        ("install_plugin", schema::<Installed>()),
        ("sync_plugins", schema::<SyncReport>()),
        ("list_models", schema::<Vec<ModelRow>>()),
        ("import_model", schema::<ImportAnswer>()),
        ("list_variables", schema::<Vec<VariableName>>()),
        ("list_declared_models", schema::<Vec<DeclaredModelRow>>()),
        ("list_model_cards", schema::<Vec<ModelCardRow>>()),
        ("installed_models", schema::<InstalledAnswer>()),
        ("download_models", schema::<ModelDownloadReport>()),
        ("prepare_workflow", schema::<Prepared>()),
        ("list_downloads", schema::<Vec<Preparation>>()),
        ("error", schema::<CoreError>()),
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// A run of which one node failed and one was held, in short: what went wrong and how to mend it, what was held, and
    /// what did not run because of them, each once; no trace, and no node that is fine.
    #[test]
    fn a_job_in_short_names_what_did_not_work() {
        let job: JobSnapshot = serde_json::from_value(json!({
            "job": "j1", "status": "failed", "graph_title": "fox", "current": null, "eta_ms": null, "outputs": [],
            "nodes": {
                "load": {"state": "done", "ms": 3}, "words": {"state": "cached"},
                "sampler": {"state": "failed", "message": "out of memory"},
                "save": {"state": "skipped"}, "send": {"state": "skipped"}, "after": {"state": "skipped"},
            },
            "error": {"node": "sampler", "kind": "out_of_memory", "message": "out of memory", "detail": "Traceback ...",
                "fix": {"ops": [{"op": "set_input", "scope": "root", "to": "load:memory_mode", "value": "model_offload"}]}},
            "held": [{"node": "send", "held": "requests", "why": "It would send a request."}],
            "not_run": [{"node": "after", "why": "needs send"}],
        }))
        .unwrap();
        let brief = serde_json::to_value(JobBrief::new(&job, &[], false)).unwrap();
        assert_eq!(brief["status"], "failed");
        assert_eq!(brief["error"]["node"], "sampler");
        assert_eq!(brief["error"]["fix"]["ops"][0]["to"], "load:memory_mode");
        assert_eq!(
            brief["failed"],
            json!([{"node": "sampler", "why": "out of memory"}])
        );
        assert_eq!(brief["held"][0]["node"], "send");
        assert_eq!(brief["skipped"], json!(["after", "save"]));
        let text = brief.to_string();
        for gone in ["Traceback", "words", "fox", "running"] {
            assert!(!text.contains(gone), "{gone} in {text}");
        }
    }
}

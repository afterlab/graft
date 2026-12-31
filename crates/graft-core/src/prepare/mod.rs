//! Preparing a workflow: everything it still needs before it can run, as one question, and the work after the answer as
//! one card. The data here is the same for the window, the assistant's chat and MCP (contract: `core-api.md` §8b);
//! [`crate::EngineApi::prepare_plan`] makes the plan, [`crate::EngineApi::prepare`] asks and starts.
//!
//! **The question.** An approval of the kind `download` whose `details` hold the plan: [`PreparePlan::asked`] reads it.
//! One row per file ([`PrepareDownload`]): title, [`size_label`](graft_types::fs_util::size_label) of `left_bytes`,
//! `source`, licence with its note, `why`. A row with `optional` has a tick, set as `chosen`; the others have none. Under
//! the rows `download_bytes` in all and `free_bytes` in `folder`. There is no speed yet, so no time is named. The answer:
//! [`LocalEngine::answer_preparation`](crate::LocalEngine::answer_preparation), or
//! [`resolve_approval`](crate::LocalEngine::resolve_approval) for "Not now".
//!
//! **The progress.** [`Preparation`], whole in every [`EngineEvent::Preparation`](crate::EngineEvent::Preparation) and in
//! [`LocalEngine::preparations`](crate::LocalEngine::preparations), also after a restart. Its `state` says which buttons
//! there are ([`PrepareAction`]).

use graft_graph::{Origin, Scope};
use graft_types::{LicenseInfo, ModelRef, NodeId, PortName};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

use crate::{ApprovalGrant, ApprovalRequest, DocId, GraphSource, JobId};

/// Where the plan stands in the `details` of the question.
pub(crate) const DETAILS: &str = "prepare";

/// What a workflow needs. Nothing is changed or downloaded to find it out.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PreparePlan {
    /// The workflow's title.
    pub title: String,
    /// What would be downloaded, one row per model.
    pub downloads: Vec<PrepareDownload>,
    /// Inputs a file on this PC fits: filled in without a download.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub found: Vec<PrepareFound>,
    /// Models no plugin declares and the workflow names no source for: the user has to get them.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unknown: Vec<PrepareUnknown>,
    /// Graft's Python parts the workflow's nodes run with, when they are not set up.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<PreparePython>,
    /// Node packs that are missing or turned off: installing one is the user's own decision, so they are only named.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub plugins: Vec<PreparePlugin>,
    /// What else keeps the workflow from running, one sentence each (an input that is not linked, no picture chosen).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
    /// Bytes to download for every chosen row and the Python parts.
    pub download_bytes: u64,
    /// Where models are downloaded to, and what is free there.
    pub folder: PathBuf,
    #[serde(default)]
    pub free_bytes: Option<u64>,
    /// What Graft leaves free there (Preferences > Storage). Added in 0.1.5.
    #[serde(default)]
    pub keep_free: u64,
    /// What other downloads that run now will still take there. Added in 0.1.5.
    #[serde(default, skip_serializing_if = "none")]
    pub promised_bytes: u64,
    /// Why nothing can be downloaded now (the disk, no network allowed). The question is not asked then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked: Option<PrepareProblem>,
    /// Nothing is missing: it can run as it is, once `found` is filled in.
    pub ready: bool,
    /// A preparation of this workflow that goes on already.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<Preparation>,
}

/// One model to download.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareDownload {
    /// The plugin that declares it and its id there.
    pub plugin: String,
    pub model: String,
    pub title: String,
    /// The file's name, or the folder's.
    pub file: String,
    pub bytes: u64,
    /// Without what an earlier download left here.
    pub left_bytes: u64,
    /// `huggingface.co/owner/name`.
    pub source: String,
    /// A page with the source and its terms.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<String>,
    /// Its `note` says what the licence leaves out (countries, commercial use).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub license: Option<LicenseInfo>,
    /// The source wants its terms accepted on `page` and a Hugging Face token.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub gated: bool,
    /// Gated, and no token is stored: say it before the download, the others go on without it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub needs_token: bool,
    /// Why this file and not another one that fits, in a few words: "fits your RTX 4090".
    pub why: String,
    /// The inputs it is for.
    pub inputs: Vec<PrepareInput>,
    /// The workflow runs without it: the row can be unticked.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub optional: bool,
    /// Whether the row is ticked.
    pub chosen: bool,
    /// Other files that fit the same inputs.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub others: Vec<PrepareOther>,
}

/// Another file for the same inputs: asked for with [`PrepareRequest::instead`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareOther {
    pub plugin: String,
    pub model: String,
    pub title: String,
    pub bytes: u64,
    /// What speaks for or against it: "larger than the card: slow".
    pub why: String,
}

/// A model input of the workflow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareInput {
    #[serde(default = "root", skip_serializing_if = "Scope::is_root")]
    pub scope: Scope,
    pub node: NodeId,
    pub port: PortName,
    /// The node as the user sees it on the canvas.
    pub title: String,
}

fn root() -> Scope {
    Scope::Root
}

fn none(bytes: &u64) -> bool {
    *bytes == 0
}

/// A file on this PC that fits an input that had none.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareFound {
    pub input: PrepareInput,
    /// Its name in `list_models`.
    pub name: String,
}

/// A model without a known source.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareUnknown {
    pub model: ModelRef,
    pub inputs: Vec<PrepareInput>,
    /// One sentence: which file it is and what the user can do.
    pub message: String,
    /// Files on this PC of the same kind and family, by name: another choice for the input, never made without asking.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub here: Vec<String>,
}

/// The Python parts (PyTorch, the packs' packages).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PreparePython {
    /// The environments to build.
    pub envs: Vec<String>,
    pub bytes: u64,
    /// Space they need in `folder` while they are unpacked.
    pub disk_bytes: u64,
    pub folder: PathBuf,
    #[serde(default)]
    pub free_bytes: Option<u64>,
    /// The question of each environment built on demand among them (what it downloads and its licence). Added in 0.1.4.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notices: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PreparePlugin {
    pub name: String,
    /// One sentence: missing, turned off and why, and where the user changes it.
    pub message: String,
}

/// Something that went wrong, in words for the user, with what helps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareProblem {
    pub help: PrepareHelp,
    pub message: String,
}

/// What to offer beside the sentence of a problem.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "help", rename_all = "snake_case")]
pub enum PrepareHelp {
    /// Retry: what has arrived is kept.
    Retry,
    /// The disk is full: free some space, or Preferences > Models > Download folder.
    DownloadFolder,
    /// Graft is set to work offline: Preferences > Network.
    Network,
    /// The terms are accepted on `page`; the token belongs in Preferences > Models. Never ask for it in a chat.
    Token { page: String },
    /// Python could not be set up: the setup screen has the details.
    Setup,
}

/// What to prepare, and how.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareRequest {
    /// An open document; its inputs are filled in. For a graph or a recipe only the files are downloaded.
    pub source: GraphSource,
    pub origin: Origin,
    /// Rows left out, as `(plugin, model)`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skip: Vec<(String, String)>,
    /// Files of [`PrepareDownload::others`] to take in place of the chosen ones.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub instead: Vec<(String, String)>,
    /// Run the workflow as soon as it is ready.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub then_run: bool,
    /// The assistant's turn: what is filled in belongs to its undo step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<String>,
    /// Consent from the user's own command line; honoured only for the origin `cli`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub approvals: Vec<ApprovalGrant>,
    /// The window showed the plan and the user clicked Download all. Honoured only for the origin `ui`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub asked: bool,
    /// The library card it was started from, as `plugin/id`: the downloads list shows it. Added in 0.1.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
}

/// Models to download without a workflow ([`crate::LocalEngine::start_download`]).
#[derive(Clone, Debug)]
pub struct DownloadRequest {
    /// The heading of its card: the model's name.
    pub title: String,
    pub what: Vec<DownloadWhat>,
    pub origin: Origin,
    /// The library card it was started from, as `plugin/id`.
    pub card: Option<String>,
    /// Downloads of one line come one after the other.
    pub line: Option<String>,
    /// Without the models a declared one does not run without: for a caller that was told of this one only.
    pub only: bool,
}

impl DownloadRequest {
    /// One thing, asked for in the window.
    pub fn new(title: impl Into<String>, what: DownloadWhat) -> Self {
        Self {
            title: title.into(),
            what: vec![what],
            origin: Origin::Ui,
            card: None,
            line: None,
            only: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DownloadWhat {
    /// A model a pack declares, with those it does not run without (see [`DownloadRequest::only`]).
    Declared { plugin: String, model: String },
    /// What a Hugging Face, Civitai or web link was found to be.
    Link(crate::sources::ResolvedModel),
}

/// The disk of the download folder.
#[derive(Clone, Debug, PartialEq)]
pub struct DownloadRoom {
    pub folder: PathBuf,
    pub free: Option<u64>,
    /// What Graft leaves free there.
    pub keep_free: u64,
    /// What the downloads that run now will still take.
    pub promised: u64,
}

impl DownloadRoom {
    /// Whether `bytes` more fit and leave the reserve; true when the disk does not say what is free.
    pub fn fits(&self, bytes: u64) -> bool {
        let need = bytes.saturating_add(self.keep_free);
        let need = need.saturating_add(self.promised);
        self.free.is_none_or(|free| free >= need)
    }

    /// What is free once `bytes` more and all that runs have arrived.
    pub fn free_after(&self, bytes: u64) -> Option<u64> {
        let taken = bytes.saturating_add(self.promised);
        self.free.map(|free| free.saturating_sub(taken))
    }
}

/// The work after the answer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Preparation {
    pub id: String,
    /// The graph id of the workflow (it stays the same over restarts), and the document while it is open. Empty for models
    /// downloaded without a workflow (0.1.5): `title` is the model's then.
    pub graph: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc: Option<DocId>,
    /// The workflow's title.
    pub title: String,
    pub state: PrepareState,
    pub files: Vec<PrepareFile>,
    /// The Python parts, when they are set up with it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python: Option<PrepareFile>,
    /// Over all files and the Python parts.
    pub done_bytes: u64,
    pub total_bytes: u64,
    /// 0 and `None` until it is known.
    pub bytes_per_sec: u64,
    #[serde(default)]
    pub seconds_left: Option<u64>,
    /// After `Done`: the workflow has no problem left. "Ready to run", with Run.
    #[serde(default)]
    pub ready: bool,
    /// After `Done`: what still keeps it from running, one sentence each.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub problems: Vec<String>,
    /// It runs by itself when it is ready; `jobs` are the runs it started.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub then_run: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub jobs: Vec<JobId>,
    /// Who asked for it, and the assistant's turn.
    pub origin: Origin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<String>,
    /// The library card it was started from, as `plugin/id`. Added in 0.1.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<String>,
    /// When it was over, in milliseconds since 1970. Added in 0.1.5.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ended_ms: Option<u64>,
    /// After `Paused` and `Cancelled`: a file is still being let go of; what it holds is not final. Added in 0.1.5.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stopping: bool,
    /// After `Cancelled`: what had arrived of unfinished files and was thrown away. Added in 0.1.5.
    #[serde(default, skip_serializing_if = "none")]
    pub removed_bytes: u64,
}

impl Preparation {
    /// Whether it is about models alone, without a workflow.
    pub fn is_download(&self) -> bool {
        self.graph.is_empty()
    }

    /// There was something to fetch.
    pub fn had_work(&self) -> bool {
        !self.files.is_empty() || self.python.is_some()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PrepareState {
    /// Pause, Cancel.
    Downloading,
    /// Resume, Cancel.
    Paused,
    /// Everything has arrived; the inputs are filled and the workflow is checked.
    Finishing,
    /// Everything is here: `ready` says whether it can run.
    Done,
    /// Some files are not here, each with its problem: Retry. The others are.
    Failed,
    /// What had not arrived was thrown away.
    Cancelled,
}

impl PrepareState {
    /// Nothing more happens by itself.
    pub fn is_over(self) -> bool {
        matches!(self, Self::Done | Self::Failed | Self::Cancelled)
    }
}

/// One line of the card.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PrepareFile {
    /// Both empty for the Python parts. For a link the site and the key of the model there.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub plugin: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub model: String,
    pub title: String,
    /// 0 for a link whose server does not say.
    pub bytes: u64,
    pub done_bytes: u64,
    pub state: PrepareFileState,
    /// What happens now, when it is more than a download: "Connection lost, trying again in 4 s".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub problem: Option<PrepareProblem>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PrepareFileState {
    Waiting,
    Downloading,
    Done,
    Failed,
}

/// The buttons of the card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PrepareAction {
    Pause,
    /// Also after a failure (Retry): the files that are not here are fetched again, from where they stopped.
    Resume,
    /// Files that have arrived stay, what is half here goes.
    Cancel,
}

impl PreparePlan {
    /// The plan a question is about; `None` for every other question.
    pub fn asked(question: &ApprovalRequest) -> Option<Self> {
        Self::deserialize(question.details.get(DETAILS)?).ok()
    }

    /// Something is to be downloaded.
    pub fn has_work(&self) -> bool {
        self.python.is_some() || self.downloads.iter().any(|d| d.chosen)
    }
}

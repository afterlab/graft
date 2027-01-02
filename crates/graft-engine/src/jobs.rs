//! Job and output records shared by the UI, CLI, IPC and MCP.

use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::PathBuf};

#[derive(
    Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(transparent)]
pub struct JobId(pub String);

impl JobId {
    /// A new time-ordered id (`j` + UUIDv7 hex).
    pub fn fresh() -> Self {
        Self(format!("j{}", uuid::Uuid::now_v7().simple()))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum JobStatus {
    Queued,
    Compiling,
    Running,
    Succeeded,
    Failed,
    Cancelled,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum NodeRunState {
    Queued,
    Cached,
    Running {
        step: u32,
        total: u32,
        activity: String,
    },
    Done {
        ms: u64,
    },
    Failed {
        message: String,
    },
    /// Stopped by a cancel while it ran.
    Cancelled,
    /// Never ran: an upstream node failed, the job was cancelled first, or the run holds what it does
    /// (`JobSnapshot.held`, `RunEvent::NodeHeld`) or what it needs (`JobSnapshot.not_run`).
    Skipped,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct JobSnapshot {
    pub job: JobId,
    pub status: JobStatus,
    pub graph_title: String,
    /// Node path → state.
    pub nodes: BTreeMap<String, NodeRunState>,
    pub current: Option<String>,
    pub eta_ms: Option<u64>,
    pub error: Option<ErrorSummary>,
    pub outputs: Vec<OutputRecord>,
    /// Node path → run info beyond the state (the Free VRAM node: `{"mode", "freed_bytes",
    /// "vram_free_bytes", "vram_total_bytes", "moved"}`).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub info: BTreeMap<String, serde_json::Value>,
    /// Why a queued job does not start: the queue is paused (`Paused: disk space …`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub paused: Option<String>,
    /// The nodes this run did not perform because it was asked to hold them. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub held: Vec<graft_graph::HeldNode>,
    /// The nodes that were skipped because they need a held one. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_run: Vec<graft_graph::NotRun>,
    /// The values this run was given in place of those of the workflow, by `node:port` (`RunRequest.sets`). Added in
    /// 0.1.6.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<String, serde_json::Value>,
    /// How long it has run, or ran; none before it starts. Added in 0.1.6.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ErrorSummary {
    pub node: Option<String>,
    /// `out_of_memory`, `worker_crashed`, `invalid_input`, …
    pub kind: String,
    pub message: String,
    pub detail: Option<String>,
    /// A one-click fix for the failure (out of memory: the `SetInput` that sets the loader's
    /// `memory_mode` to `model_offload`), applied as an edit transaction on the job's document.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fix: Option<graft_graph::Transaction>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OutputRecord {
    pub job: JobId,
    pub node: String,
    pub port: String,
    /// Position among the files of this output: the file's index in a list; for a node run once per
    /// element of a mapped list (map, loop), the element index (times the files each run made, plus the
    /// file's own index), so records sort in list order whatever order the elements finished in.
    pub index: u32,
    pub path: PathBuf,
    pub mime: String,
    pub bytes: u64,
    pub width: Option<u32>,
    pub height: Option<u32>,
    pub duration_ms: Option<u64>,
    pub kind: OutputKind,
    /// A [`RunManifest`](crate::RunManifest) as JSON, there once the job has ended: `<data>/output-records/open/<job>.json`,
    /// or `<file>.graft-manifest.json` beside a preview and, with `[outputs] details_file` on, beside a saved output. The
    /// newest ones stay there; [`records::present`](crate::records::present) brings one back.
    pub manifest: PathBuf,
    /// The file metadata its producer gave (`FileValue.meta`: mime, width, height, fps, frames,
    /// duration_ms, sample_rate, channels, has_audio, codec, role, poster; control-media.md §5.1);
    /// `null` when none.
    #[serde(default, skip_serializing_if = "serde_json::Value::is_null")]
    pub meta: serde_json::Value,
    /// The content of a small text output (`text/plain`, up to 64 KiB), so the CLI and agents can read
    /// a text result without the file (a preview's file goes away with the session).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    /// The preview is no longer kept: it made room for newer ones, and its file is gone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub removed: bool,
}

/// What every view says in place of a preview whose file made room for newer ones (`OutputRecord.removed`).
pub const NO_LONGER_KEPT: &str = "preview no longer kept";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Saved,
    /// Session temp (`<data>/tmp/session-<pid>/<job>/`); removed when the app or command exits, or earlier when
    /// newer previews need the room (`StorageLimits.temp`).
    Preview,
}

/// One job of a run request that queued several (`count` above 1): the request's first job names the batch,
/// `index` counts from 1 to `total`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct JobBatch {
    pub first: JobId,
    pub index: u32,
    pub total: u32,
}

/// Events the runtime emits; the core facade wraps them into `EngineEvent`.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RunEvent {
    JobQueued {
        job: JobId,
        /// The job's place in the batch its run request queued (a count above 1), whoever sent it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        batch: Option<JobBatch>,
    },
    JobStarted {
        job: JobId,
    },
    NodeState {
        job: JobId,
        node: String,
        state: NodeRunState,
    },
    NodeProgress {
        job: JobId,
        node: String,
        step: u32,
        total: u32,
        activity: String,
        message: Option<String>,
    },
    /// RGB8, ≤ 512 px side.
    NodePreview {
        job: JobId,
        node: String,
        step: u32,
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    /// A piece of the sound a node streams while it runs (`ctx.stream`, `ctx.audio_chunk`): `channels` interleaved
    /// little-endian f32 samples at `sample_rate` for output `port`, in order. Not progress: a
    /// subscriber gets every chunk.
    NodeAudio {
        job: JobId,
        node: String,
        port: String,
        sample_rate: u32,
        channels: u32,
        pcm: Vec<u8>,
    },
    /// A piece of the text a node writes while it runs (`ctx.stream`), for output `port`, in order: it adds to what came
    /// before. Not progress: a subscriber gets every piece.
    NodeText {
        job: JobId,
        node: String,
        port: String,
        text: String,
    },
    /// A picture a node finished while it still runs (`ctx.stream`), for output `port`: RGB8, ≤ 512 px side. `index` counts
    /// the pictures of the port from 0. A later one replaces it, so a subscriber that is far behind may miss some.
    NodeImage {
        job: JobId,
        node: String,
        port: String,
        index: u32,
        width: u32,
        height: u32,
        rgb: Vec<u8>,
    },
    /// A node warned in plain words while it ran, for example that a setting had no effect in this run.
    /// Sent again when the node's result comes from the cache. The same text is in the log.
    NodeWarning {
        job: JobId,
        node: String,
        message: String,
    },
    /// A node does not run because the run holds what it does; its state is `skipped`. Added in 0.1.6.
    NodeHeld {
        job: JobId,
        #[serde(flatten)]
        held: graft_graph::HeldNode,
    },
    JobFinished {
        job: JobId,
        status: JobStatus,
        outputs: Vec<OutputRecord>,
        error: Option<ErrorSummary>,
    },
    /// An output node finished (cache hits included) with these files, before the job ends.
    NodeOutputs {
        job: JobId,
        node: String,
        outputs: Vec<OutputRecord>,
    },
    WorkerState {
        env: String,
        state: String,
    },
    Log {
        level: String,
        source: String,
        message: String,
    },
}

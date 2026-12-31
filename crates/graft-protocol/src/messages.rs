//! Messages. Unknown fields are ignored; an unknown message type is answered with `ReqError` or
//! logged, never fatal.

use crate::values::*;
use graft_types::{PortName, WorkerKind};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type TaskId = u64;
pub type ReqId = u64;
pub type StreamId = u64;

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HostMsg {
    Init(Init),
    Execute(Execute),
    Call(Call),
    Cancel {
        task: TaskId,
        reason: CancelReason,
    },
    /// What changed for a running task (provisional): only to a worker whose `hello` lists [`FEATURE_LIVE`]. A task that has
    /// ended ignores it.
    Live(Live),
    /// Drop worker-resident values.
    Release {
        values: Vec<ValueId>,
    },
    /// Materialise a value for the host (previews, outputs, disk cache, cross-environment edges).
    Export {
        req: ReqId,
        value: ValueId,
        mode: TransferMode,
    },
    /// A host-provided value (shm / chunks / file).
    Import {
        req: ReqId,
        value: ValueId,
        desc: ValueDesc,
    },
    Chunk(Chunk),
    /// The host finished reading a worker-created shm segment; the worker may unlink it.
    TransferDone {
        segment: String,
    },
    ModelCmd {
        req: ReqId,
        cmd: ModelCmd,
    },
    Query {
        req: ReqId,
        what: QueryKind,
    },
    Ping {
        nonce: u64,
    },
    Shutdown {
        grace_ms: u32,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerMsg {
    /// First frame, unprompted.
    Hello(Hello),
    Ready(Ready),
    InitFailed {
        error: ErrorInfo,
    },
    Started {
        task: TaskId,
    },
    Progress(Progress),
    Preview(Preview),
    /// A piece of audio a node produced while it runs (streamed playback, `ctx.audio_chunk`).
    AudioChunk(AudioChunk),
    /// A piece of text a task writes while it runs (`ctx.stream`).
    TextChunk(TextChunk),
    /// A picture a node finished while it still runs (`ctx.stream`).
    ImageChunk(ImageChunk),
    Log(LogLine),
    Result {
        task: TaskId,
        outputs: BTreeMap<PortName, ValueDesc>,
        stats: TaskStats,
    },
    /// The end of a `call`: what the function returned.
    Done {
        task: TaskId,
        result: serde_json::Value,
        stats: TaskStats,
    },
    Failed {
        task: TaskId,
        error: ErrorInfo,
    },
    Cancelled {
        task: TaskId,
    },
    Exported {
        req: ReqId,
        desc: ValueDesc,
    },
    Imported {
        req: ReqId,
        value: ValueId,
    },
    Chunk(Chunk),
    /// The worker finished reading a host-created shm segment.
    TransferDone {
        segment: String,
    },
    /// After every task and whenever residency changes.
    ModelState(ModelState),
    ReqError {
        req: ReqId,
        error: ErrorInfo,
    },
    /// Answered by the reader thread even while the executor is busy.
    Pong {
        nonce: u64,
        busy: Option<TaskId>,
    },
    Bye,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Hello {
    pub protocol: String,
    pub version: (u16, u16),
    pub worker_kind: WorkerKind,
    pub sdk_version: String,
    pub pid: u32,
    pub runtime: RuntimeInfo,
    pub devices: Vec<DeviceInfo>,
    /// What this worker can do; the host picks the transfer mode per edge.
    pub transfer: Vec<TransferMode>,
    pub max_frame: u32,
    /// Messages beyond protocol 1.0 this worker knows ([`FEATURE_LIVE`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub features: Vec<String>,
}

/// A worker with this in `Hello.features` takes `live` messages.
pub const FEATURE_LIVE: &str = "live";

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct RuntimeInfo {
    pub python: Option<String>,
    pub torch: Option<String>,
    pub cuda: Option<String>,
    pub platform: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct DeviceInfo {
    pub index: u32,
    /// `cuda` | `rocm` | `mps` | `cpu`.
    pub kind: String,
    pub name: String,
    pub total_bytes: u64,
    #[serde(default)]
    pub capability: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Init {
    pub worker_id: String,
    pub env_id: String,
    pub plugins: Vec<PluginLoad>,
    pub settings: WorkerSettings,
    pub dirs: WorkerDirs,
    /// Host prefix ↔ worker prefix (WSL2: `C:\` ↔ `/mnt/c`); empty natively.
    #[serde(default)]
    pub path_map: Vec<(String, String)>,
    /// Segment name prefix, unique per app instance.
    pub shm_prefix: String,
    pub log_level: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginLoad {
    pub name: String,
    pub version: String,
    pub root: String,
    /// The hash of all declarations. The worker warns when its own differs: the manifest is stale.
    pub manifest_hash: String,
    /// The hash of what a run depends on (node ids, versions, entries, port names and types). The worker
    /// refuses a plugin whose declarations give another one. Without it `manifest_hash` decides.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_hash: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerSettings {
    pub device_index: u32,
    #[serde(default)]
    pub vram_budget_bytes: Option<u64>,
    #[serde(default)]
    pub ram_budget_bytes: Option<u64>,
    /// Available system memory below which idle models leave RAM before another one comes in.
    #[serde(default)]
    pub ram_keep_free_bytes: Option<u64>,
    /// `auto` | `gpu` | `model_offload` | `sequential_offload`.
    pub memory_mode: String,
    /// `sdpa` (default).
    pub attention: String,
    pub deterministic: bool,
    /// `latent_rgb` (cheap linear map) | `none`.
    pub preview_method: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct WorkerDirs {
    pub temp: String,
    pub cache: String,
    pub outputs: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Ready {
    /// Full node type ids this worker serves.
    pub nodes: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Plugins this worker left out, and why. The others are served.
    #[serde(default)]
    pub failed: Vec<PluginFailure>,
}

/// A plugin that did not load, or that needs one that did not.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PluginFailure {
    pub plugin: String,
    pub error: ErrorInfo,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Execute {
    pub task: TaskId,
    pub job: String,
    pub node_path: String,
    /// Full node type id.
    pub node_type: String,
    /// Implementation entry from the manifest: `graft_core.sampling.nodes:sampler`.
    pub entry: String,
    pub inputs: BTreeMap<PortName, ValueDesc>,
    /// Outputs consumed downstream (others may be skipped).
    pub want: Vec<PortName>,
    #[serde(default)]
    pub cache_key: Option<String>,
    pub preview: PreviewSpec,
    #[serde(default)]
    pub hints: ExecHints,
    /// The run's outputs folder (`ctx.outputs_dir` of every node); none: the one of `init`.
    #[serde(default)]
    pub outputs_dir: Option<String>,
    /// The folders searched for models when the task was sent, for files a node or a preview finds by name. Empty (an
    /// app before 0.1.1): the worker's `GRAFT_MODEL_DIRS`.
    #[serde(default)]
    pub model_roots: Vec<String>,
    /// Output nodes: manifest and graph JSON to embed, output dir, filename prefix.
    #[serde(default)]
    pub sink: Option<SinkCtx>,
    /// Side-effect nodes only.
    #[serde(default)]
    pub effect: Option<EffectCtx>,
}

/// New values of a running task's live inputs, where the sound it streams is played, and the wish that it finishes. Every
/// part may be missing: it is then as before.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Live {
    pub task: TaskId,
    /// The inputs that changed, checked against their ports.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub values: BTreeMap<PortName, ValueDesc>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub playback: Option<Playback>,
    /// End early and return what there is.
    #[serde(default)]
    pub finish: bool,
}

/// How far a streamed sound has been heard.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Playback {
    /// Seconds from its start; none: nobody plays it (any more).
    #[serde(default)]
    pub position_s: Option<f64>,
    /// `false`: paused, or waiting for more sound.
    pub playing: bool,
}

/// Runs a function of a plugin that no node is behind (a step of the assistant). It gets the context a node gets and
/// `params` as keyword arguments. Answered like `execute`, but with `done` instead of `result`.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Call {
    pub task: TaskId,
    pub plugin: String,
    /// `module:function` in the plugin's own `src`.
    pub entry: String,
    #[serde(default)]
    pub params: BTreeMap<String, serde_json::Value>,
    /// As in `execute`.
    #[serde(default)]
    pub model_roots: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PreviewSpec {
    pub enabled: bool,
    pub max_side: u32,
    pub min_interval_ms: u32,
    /// `latent_rgb` | `taesd` | `none`; empty: the method the worker started with.
    #[serde(default)]
    pub method: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ExecHints {
    #[serde(default)]
    pub memory_mode: Option<String>,
    #[serde(default)]
    pub device_index: Option<u32>,
    #[serde(default)]
    pub dtype: Option<String>,
    /// Set by the host's one automatic retry after `OutOfMemory` in auto mode.
    #[serde(default)]
    pub oom_retry: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct SinkCtx {
    pub manifest_json: String,
    pub graph_json: String,
    pub output_dir: String,
    pub filename_prefix: String,
    /// The folders searched for models when the task was sent (a merge node tells where its file can be picked).
    #[serde(default)]
    pub model_roots: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EffectCtx {
    pub idempotency_key: String,
    pub approved: bool,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CancelReason {
    User,
    JobFailed,
    Shutdown,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Progress {
    pub task: TaskId,
    pub step: u32,
    pub total: u32,
    /// `load` | `encode` | `sample` | `decode` | `upscale` | `detect` | `hash` | `other`.
    pub activity: String,
    #[serde(default)]
    pub message: Option<String>,
}

/// Cheap latent→RGB preview, RGB8, ≤ `max_side`, at most every `min_interval_ms`.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Preview {
    pub task: TaskId,
    pub step: u32,
    pub width: u32,
    pub height: u32,
    #[serde(with = "serde_bytes")]
    #[schemars(with = "BinaryData")]
    pub rgb: Vec<u8>,
}

/// A piece of audio produced while a task runs: `channels` interleaved little-endian f32 samples at
/// `sample_rate`, in order per `port`. The host plays or stores it; a task may send none.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AudioChunk {
    pub task: TaskId,
    pub port: PortName,
    pub sample_rate: u32,
    pub channels: u32,
    #[serde(with = "serde_bytes")]
    #[schemars(with = "BinaryData")]
    pub pcm: Vec<u8>,
}

/// A piece of text a task writes while it runs, in order per task. `port`: the output it belongs to, or for a `call`
/// what it is (the assistant: `answer`, `thinking`, `tool`).
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TextChunk {
    pub task: TaskId,
    pub port: PortName,
    pub text: String,
}

/// A picture of output `port` that is finished while the task still runs, small: RGB8, at most 512 px a side. `index`
/// counts the pictures of the port from 0; of several that come at once only the last is sent.
#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ImageChunk {
    pub task: TaskId,
    pub port: PortName,
    pub index: u32,
    pub width: u32,
    pub height: u32,
    #[serde(with = "serde_bytes")]
    #[schemars(with = "BinaryData")]
    pub rgb: Vec<u8>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LogLine {
    pub level: String,
    pub message: String,
    #[serde(default)]
    pub task: Option<TaskId>,
    #[serde(default)]
    pub logger: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TaskStats {
    pub ms: u64,
    #[serde(default)]
    pub peak_vram_bytes: Option<u64>,
    #[serde(default)]
    pub memory_mode: Option<String>,
    /// What the resident values this task made hold, and the inputs whose size it changed (a clip that
    /// read its frames). The host bounds its result cache by these numbers.
    #[serde(default)]
    pub sizes: Vec<ValueSize>,
}

/// The memory one resident value holds: every tensor storage and buffer it reaches. Models it refers to
/// are not part of it (`ModelState` lists those).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ValueSize {
    pub id: ValueId,
    pub parts: Vec<MemPart>,
}

/// One tensor storage or buffer. Values that share it name the same `storage`, so it counts once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemPart {
    /// A number the worker gives the storage for as long as a resident value uses it.
    pub storage: u64,
    pub bytes: u64,
    /// On the accelerator instead of in RAM.
    #[serde(default)]
    pub vram: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ErrorInfo {
    pub kind: ErrorKind,
    /// One sentence for the node badge / MCP.
    pub message: String,
    /// Traceback or last stderr lines.
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub hint: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ErrorKind {
    InvalidInput,
    OutOfMemory,
    Cancelled,
    Dependency,
    ModelLoad,
    Unsupported,
    WorkerCrashed,
    Protocol,
    Internal,
    #[serde(other)]
    Unknown,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "cmd", rename_all = "snake_case")]
pub enum ModelCmd {
    Unload {
        key: String,
    },
    UnloadAll,
    Offload {
        key: String,
        tier: Tier,
    },
    /// Offload LRU unpinned models until free ≥ target.
    TrimVram {
        target_free: u64,
    },
    /// Warm the next model set into CPU RAM while the GPU is busy.
    Prefetch {
        descriptor: Descriptor,
        tier: Tier,
    },
    /// The Free VRAM node and the app's Free VRAM action: move (or drop) every unpinned model that is
    /// not kept loaded, then empty the accelerator cache and the pinned host cache. `target_free`
    /// (bytes) is used by `trim` only.
    FreeVram {
        mode: FreeMode,
        #[serde(default)]
        target_free: Option<u64>,
    },
    /// A run takes the card: the models a `call` used leave the accelerator. They stay in RAM while `keep_ram` bytes
    /// remain available beside them, else they are dropped to their file.
    YieldCard {
        keep_ram: u64,
    },
}

/// How `free_vram` frees the accelerator: `offload` moves accelerator models to the CPU tier (fast to
/// bring back), `unload` drops them from the worker (VRAM and RAM), `trim` offloads the least recently
/// used ones until `target_free` bytes are free.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum FreeMode {
    #[default]
    Offload,
    Unload,
    Trim,
}

/// A model's residency, chosen on its loader (`residency` input). `auto`: the manager places and evicts
/// it as it sees fit. `keep_loaded`: stays loaded across runs (never dropped from the worker, skipped by
/// Free VRAM, moved off the accelerator only when a call cannot fit otherwise, and the worker skips its
/// idle shutdown); only an explicit unload (Unload model, Unload All Models) drops it. `unload_after_use`:
/// dropped from the worker when the node that used it ends.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Residency {
    #[default]
    Auto,
    KeepLoaded,
    UnloadAfterUse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    Gpu,
    Cpu,
    Mmap,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QueryKind {
    ModelState,
    Memory,
    Values,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelState {
    /// Set when this frame answers a `model_cmd` or `query` (its `req`); `None` for the frames that
    /// follow a task or a residency change.
    #[serde(default)]
    pub reply_to: Option<ReqId>,
    pub entries: Vec<ModelEntryState>,
    #[serde(default)]
    pub vram: Option<MemInfo>,
    pub ram: MemInfo,
    /// Host memory the worker holds pinned (page-locked) for accelerator transfers, group offloading's
    /// copies included; counted against `ram_budget_bytes`.
    #[serde(default)]
    pub pinned_host_bytes: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ModelEntryState {
    pub key: String,
    pub label: String,
    #[serde(default)]
    pub arch: Option<String>,
    pub bytes: u64,
    pub tier: Tier,
    /// In use by the running call (cannot move right now).
    pub pinned: bool,
    pub last_used_ms: u64,
    #[serde(default)]
    pub residency: Residency,
    /// Last used by a `call`, not by a node: the assistant's model.
    #[serde(default)]
    pub assistant: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct MemInfo {
    pub total: u64,
    pub free: u64,
    #[serde(default)]
    pub reserved: Option<u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Chunk {
    pub stream: StreamId,
    pub seq: u32,
    pub last: bool,
    #[serde(with = "serde_bytes")]
    #[schemars(with = "BinaryData")]
    pub data: Vec<u8>,
}

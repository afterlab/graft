<!-- proposal-contracts, part 3 of 5; continued from part-2.md -->

## 7. Contract C5 — worker protocol (`leaxer-protocol`)

### 7.1 Transport and framing

- Child process; the host owns stdin/stdout/stderr pipes. **Frames on stdin (host→worker) and on the
  worker's protocol fd (worker→host)**; stderr is free-form log text captured into the log console.
- Frame = `u32` little-endian payload length ‖ payload. Payload = one msgpack map (named fields,
  `rmp_serde::to_vec_named`), externally tagged by a `"type"` field. Maximum frame size is negotiated
  (default 64 MiB); larger data never goes inline.
- **Protecting the protocol stream from stray prints**: before importing anything else, the SDK
  duplicates fd 1 to a private fd for frames, then points fd 1 at fd 2 (`os.dup2(2, 1)`) and sets
  `sys.stdout = sys.stderr`. Prints from model code — Python or native libraries — land in the log
  instead of corrupting frames. Works identically on Windows (CRT fds).
- Unknown fields are ignored; unknown message types are answered with `ReqError`/logged, never fatal.
- Protocol identity `"leaxer-worker"`, version `(major, minor)` = `(1, 0)`. Major mismatch → host refuses
  the worker with an actionable error (environment needs SDK update).
- The same framing and codec serve the app IPC (§10.1).

### 7.2 Messages

```rust
// host → worker
#[serde(tag = "type", rename_all = "snake_case")]
pub enum HostMsg {
    Init(Init),
    Execute(Execute),
    Cancel { task: TaskId, reason: CancelReason },             // user | job_failed | shutdown
    Release { values: Vec<ValueId> },                          // drop worker-resident values
    Export { req: ReqId, value: ValueId, mode: TransferMode }, // materialise a value for the host
    Import { req: ReqId, value: ValueId, desc: ValueDesc },    // host-provided value (shm/chunks/file)
    Chunk { stream: StreamId, seq: u32, last: bool, data: ByteBuf },
    TransferDone { segment: String },                          // host finished reading a worker shm segment
    ModelCmd { req: ReqId, cmd: ModelCmd },
    Query { req: ReqId, what: QueryKind },                     // model_state | memory | values
    Ping { nonce: u64 },
    Shutdown { grace_ms: u32 },
}

// worker → host
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerMsg {
    Hello(Hello),                         // first frame, unprompted
    Ready(Ready), InitFailed { error: ErrorInfo },
    Started { task: TaskId },
    Progress(Progress),
    Preview(Preview),
    Log(LogLine),                         // structured log from the SDK logger
    Result { task: TaskId, outputs: BTreeMap<PortName, ValueDesc>, stats: TaskStats },
    Failed { task: TaskId, error: ErrorInfo },
    Cancelled { task: TaskId },
    Exported { req: ReqId, desc: ValueDesc },
    Imported { req: ReqId, value: ValueId },
    Chunk { stream: StreamId, seq: u32, last: bool, data: ByteBuf },
    TransferDone { segment: String },     // worker finished reading a host shm segment
    ModelState(ModelState),               // after every task and whenever residency changes
    ReqError { req: ReqId, error: ErrorInfo },
    Pong { nonce: u64, busy: Option<TaskId> },
    Bye,
}
```

```rust
pub struct Hello {
    pub protocol: String, pub version: (u16, u16),
    pub worker_kind: WorkerKind, pub sdk_version: String, pub pid: u32,
    pub runtime: RuntimeInfo,          // python, torch, cuda/rocm versions, platform triple
    pub devices: Vec<DeviceInfo>,      // { index, kind: cuda|rocm|mps|cpu, name, total_bytes, capability }
    pub transfer: Vec<TransferMode>,   // what this worker can do: inline | chunked | shm | file
    pub max_frame: u32,
}
pub struct Init {
    pub worker_id: WorkerId, pub env_id: EnvId,
    pub plugins: Vec<PluginLoad>,      // { name, version, root, manifest_hash }
    pub settings: WorkerSettings,      // device index, vram/ram budgets, default memory mode,
                                       // attention backend, deterministic flag, preview method
    pub dirs: WorkerDirs,              // temp, cache, outputs, configs
    pub path_map: Vec<PathMapping>,    // host prefix ↔ worker prefix (WSL2: C:\ ↔ /mnt/c); empty natively
    pub shm_prefix: String,            // segment name prefix, unique per app instance
    pub log_level: LogLevel,
}
pub struct Ready { pub nodes: Vec<String>, pub warnings: Vec<String> }

pub struct Execute {
    pub task: TaskId, pub job: JobId, pub node_path: String,
    pub node_type: String,             // full type id
    pub entry: String,                 // implementation entry from the manifest
    pub inputs: BTreeMap<PortName, ValueDesc>,
    pub want: Vec<PortName>,           // outputs consumed downstream (others may be skipped)
    pub cache_key: Option<String>,     // hex, for logs and worker-side memo
    pub preview: PreviewSpec,          // { enabled, max_side, min_interval_ms }
    pub hints: ExecHints,              // memory_mode override, device, dtype policy
    pub sink: Option<SinkCtx>,         // output nodes: { manifest_json, graph_json, output_dir, filename_prefix }
    pub effect: Option<EffectCtx>,     // side-effect nodes: { idempotency_key, approved: true }
}
pub struct Progress { pub task: TaskId, pub step: u32, pub total: u32, pub activity: Activity,
                      pub message: Option<String> }        // Activity: load|encode|sample|decode|upscale|io|other
pub struct Preview { pub task: TaskId, pub step: u32, pub width: u32, pub height: u32,
                     pub format: PreviewFormat, pub data: ByteBuf }   // rgba8 | jpeg; ≤ max_side
pub struct TaskStats { pub wall_ms: u64, pub peak_vram: Option<u64>, pub loaded: Vec<String> }
pub struct ErrorInfo { pub kind: ErrorKind, pub message: String, pub detail: Option<String>,
                       pub node_path: Option<String>, pub hint: Option<String> }
pub enum ErrorKind { InvalidInput, ModelLoad, OutOfMemory, Cancelled, Unsupported, Dependency,
                     Internal, WorkerCrashed, Timeout, Unknown(String) }
```

### 7.3 Values

```rust
pub struct ValueDesc { pub ty: Type, pub repr: ValueRepr, pub meta: ValueMeta }
pub enum ValueRepr {
    Inline(InlineValue),          // Int/Float/String/Bool/resolved Seed/ModelRef/FileRef/small lists
    Resident { id: ValueId, worker: WorkerId, descriptor: Option<Descriptor> },
    Shm(ShmRef),
    Chunked { stream: StreamId, bytes: u64 },
    File { path: String, delete_after: bool },
    Bytes(ByteBuf),               // ≤ 1 MiB
}
pub struct ShmRef { pub segment: String, pub len: u64, pub tensors: Vec<TensorView> }
pub struct TensorView { pub name: String, pub dtype: DType, pub shape: Vec<u64>, pub offset: u64 }
pub struct Descriptor(pub serde_json::Value);   // how to rematerialise (models): loader entry + args + patches
pub enum ValueMeta {
    None,
    Image { batch: u32, height: u32, width: u32, channels: u32 },
    Mask { batch: u32, height: u32, width: u32 },
    Latent { arch: ArchId, batch: u32, channels: u32, height: u32, width: u32, noise_mask: bool },
    Conditioning { arch: ArchId, entries: u32, tokens: u32 },
    Model { arch: ArchId, name: String, sha256: Option<String>, patches: u32, prediction: Option<String> },
    Audio { sample_rate: u32, channels: u32, samples: u64 },
    Video { fps: f32, frames: u64, width: u32, height: u32, audio: bool },
    Opaque { kind: OpaqueKind, summary: String },
    Other(serde_json::Value),
}
```

- Results normally come back as `Resident` handles; the bytes stay in the worker.
- `Resident { descriptor: Some(..) }` (models, clips, VAEs, upscale models) can be rebuilt by any worker of
  the same environment from the descriptor, so these values survive worker restarts and move between
  workers without bytes.
- A tensor value leaves a worker only via `Export`: for previews/outputs the host prefers `shm`; for
  the disk cache it asks `shm` and writes safetensors; across environments the host exports from A and
  imports into B. On WSL2 (no shared memory across the VM boundary) `chunked` or `file` (a path under a
  shared folder, translated by `path_map`) is used — chosen from the `transfer` capabilities in `Hello`.

### 7.4 Shared memory

- Segment names: `{shm_prefix}-{worker_id}-{seq}`. Linux/macOS: POSIX `shm_open` (`rustix::shm` on the
  host; Python `multiprocessing.shared_memory.SharedMemory(name, create, size, track=False)` on the
  worker — `track=False` (Python ≥ 3.13 [mem]) stops the resource tracker from unlinking segments the
  other side still uses). Windows: named file mappings (`CreateFileMappingW/OpenFileMappingW/MapViewOfFile`
  via `windows-sys`; Python's `SharedMemory` uses the same API).
- **Ownership**: the creator writes, sends the `ShmRef`, and keeps the segment (and on Windows its
  handle, which is what keeps a mapping alive) until the reader replies `TransferDone { segment }`; then
  it unlinks/closes. Segments are recycled from a small per-size-class pool to avoid churn.
- Layout: tensors contiguous, 64-byte aligned, little-endian, described by `TensorView`.

### 7.5 Progress, previews, cancel

- The SDK sends `Progress` per sampler step (throttled to ≥ 30 ms apart) and `Preview` at most every
  `min_interval_ms` (default 250 ms), computed on the worker with a per-arch latent→RGB linear map
  (§13.6), ≤ `max_side` (default 320 px), RGBA8 inline.
- **Cancel**: the worker runs a reader thread that decodes frames while the executor thread runs a
  node. `Cancel` sets that task's flag immediately; `ctx.check_cancelled()` (called by every SDK sampler
  step, by model loading between shards, and by tiled loops) raises `leaxer.Cancelled` → `Cancelled`
  reply. If no reply arrives within `cancel_grace_ms` (default 5000), the host kills the worker; the
  task still reports `Cancelled` (not a crash) and the worker restarts on demand.
- **Ping**: the host pings an executing worker every 10 s; the reader thread answers even while CUDA
  work holds the executor. Missing pongs for 60 s mark the worker `unresponsive` in the UI (the user may
  kill it); they do not auto-kill, because legitimate model loads can block the GIL.

### 7.6 Crashes, restarts, idle shutdown

- EOF on the protocol pipe or process exit → every in-flight and queued task of that worker fails with
  `WorkerCrashed { exit code / signal, last 200 stderr lines }`; the job fails cleanly with that message.
- Resident values of the dead worker are invalidated; descriptor-backed ones remain valid.
- Restart is lazy (next task needing that environment), with backoff 1 s → 2 s → 5 s; three crashes in
  60 s disable the environment until the user retries from the UI.
- Idle shutdown: no task for `idle_timeout` (default 10 min, setting) → `Shutdown { grace_ms: 5000 }` →
  kill if still alive. Frees VRAM. `ModelCmd::UnloadAll` is the cooperative alternative; killing the
  worker is the fallback for code that will not release memory (R§6).
- Orphan prevention: Linux `PR_SET_PDEATHSIG` in `pre_exec`; Windows Job Object with
  `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; every OS: the worker exits when stdin reaches EOF.

### 7.7 Model state and commands

```rust
pub enum ModelCmd {
    Unload { key: String }, UnloadAll,
    Offload { key: String, tier: Tier },           // Tier: gpu | cpu | mmap
    TrimVram { target_free: u64 },                 // offload LRU unpinned models until free ≥ target
    Prefetch { descriptor: Descriptor, tier: Tier }, // warm the next model into CPU RAM
}
pub struct ModelState {
    pub entries: Vec<ModelEntryState>,             // { key, label, arch, bytes, tier, pinned, last_used_ms }
    pub vram: Option<MemInfo>,                     // { total, free, torch_reserved }
    pub ram: MemInfo,
}
```

### 7.8 Worker kinds and launch

```rust
pub enum WorkerLaunch {
    Python { python: PathBuf, env_dir: PathBuf },                   // `<env>/bin/python -I -X utf8 -m leaxer.worker`
    Native { exe: PathBuf, args: Vec<String> },                     // same protocol, product scope
    Wsl2 { distro: String, python: String, env_dir: String },       // `wsl.exe -d <distro> -- <python> -m leaxer.worker`
    ComfyCompat { python: PathBuf, comfy_root: PathBuf },           // adapter worker hosting ComfyUI nodes
}
```

Only `Python` is implemented in the prototype; the others are accepted by the parser, shown in
manifests and rejected at launch with `Unsupported`. Their needs (no shm, path translation, a node set
discovered by a scan) are already expressed by `transfer`, `path_map` and `ImplSpec`.

Worker environment variables set by the host: `PYTHONNOUSERSITE=1`, `PYTHONUTF8=1`, `HF_HUB_OFFLINE=1`
and `TRANSFORMERS_OFFLINE=1` (configs are vendored; nothing gated is ever fetched),
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Linux only), `LEAXER_WORKER=1`.

### 7.9 Schema

The Rust types derive `schemars::JsonSchema`; `cargo xtask schema` writes `protocol/worker.schema.json`
and generates `python/leaxer-sdk/src/leaxer/_protocol.py` (dataclasses + encode/decode helpers) from it.
Both files are committed; the Rust types are the one place the protocol is defined.


---

## 8. Contract C6 — Python SDK surface (package `leaxer`)

### 8.1 Declaring nodes

```python
import leaxer as lx
from leaxer import In, Out, Context

@lx.node(
    id="Sampler", version="1.0", title="Sampler", category="sampling",
    type_params={"A": lx.arch()},
    inputs=[
        In("model", "Model<A>"), In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True), In("latent", "Latent<A>"),
        In("seed", "Seed", default=lx.seed("random")),
        In("steps", "Int", default=28, min=1, max=200, widget=lx.w.slider()),
        In("cfg", "Float", default=6.0, min=0.0, max=30.0, step=0.1),
        In("sampler", "String", default="euler", choices=lx.SAMPLERS),
        In("scheduler", "String", default="normal", choices=lx.SCHEDULERS),
        In("denoise", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("cfg_rescale", "Float", default=0.0, min=0.0, max=1.0, advanced=True),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu", models=["model"], chain=True, cache="disk",
    comfy=lx.comfy("KSampler", inputs={"latent_image": "latent", "sampler_name": "sampler"}),
)
def sampler(ctx: Context, *, model, positive, negative, latent, seed, steps, cfg,
            sampler, scheduler, denoise, cfg_rescale) -> dict:
    ...
    return {"latent": result}
```

- The decorator only records a declaration; importing a plugin has no side effects beyond that.
- Inputs arrive as Python objects: scalars as `int/float/str/bool`, `Seed` as `int` (resolved),
  `ModelFile` as `lx.ModelFileRef(path, sha256, name, arch)` (path already translated and, on Windows,
  `\\?\`-prefixed when long), tensors as the SDK value classes below, lists as `list`.
- `@lx.opaque("leaxer.core.detections")` registers a class with `to_bundle() -> (dict[str, Tensor], dict)`
  and `from_bundle(tensors, meta)` — the only way opaque values cross a process boundary (no pickle).
- Variadic inputs arrive as a list in port-index order.

### 8.2 Value classes (`leaxer.types`)

```python
@dataclass
class ImageValue:   tensor: torch.Tensor                 # [B,H,W,C] float32 0..1, any device
@dataclass
class MaskValue:    tensor: torch.Tensor                 # [B,H,W] float32 0..1
@dataclass
class LatentValue:  samples: torch.Tensor                # [B,C,h,w] model latent space (VAE scale/shift applied, 13.2)
                    arch: str
                    noise_mask: torch.Tensor | None = None   # [B,1,h,w]
                    batch_index: list[int] | None = None
@dataclass
class CondEntry:    cross_attn: torch.Tensor              # [B,T,D]
                    pooled: torch.Tensor | None           # [B,P]
                    extras: dict                          # time_ids, guidance, mask, area, strength, …
@dataclass
class ConditioningValue: arch: str; entries: list[CondEntry]
class ModelHandle:  descriptor: dict; key: str; arch: str      # Model/Clip/Vae/upscale handles
```

### 8.3 Context

```python
class Context:
    task_id: str
    node_path: str
    device: torch.device                     # selected compute device
    dtypes: DTypePolicy                      # unet/transformer, text encoder, vae, compute dtypes
    memory_mode: str                         # auto | gpu | model_offload | sequential_offload
    log: logging.Logger                      # forwarded as Log frames
    models: ModelManager

    def progress(self, step: int, total: int, activity: str = "sample", message: str | None = None) -> None
    def preview(self, value: LatentValue | ImageValue | torch.Tensor, *, arch: str | None = None) -> None
    def check_cancelled(self) -> None        # raises lx.Cancelled
    @property
    def cancelled(self) -> bool
    def step_callback(self, total: int, *, arch: str | None) -> Callable[[int, torch.Tensor], None]
                                             # progress + throttled preview + cancel check, for samplers
    def generator(self, seed: int) -> torch.Generator          # always a CPU generator
    def noise(self, seed: int, shape, *, dtype=torch.float32) -> torch.Tensor   # CPU randn → ctx.device
    def temp_path(self, suffix: str) -> Path
    def sink(self) -> SinkCtx | None         # output nodes: manifest/graph JSON, output dir, prefix
    def emit_file(self, path: Path, mime: str, *, meta: dict | None = None) -> lx.FileValue
    def resolve_model(self, ref: lx.ModelFileRef) -> Path
```

### 8.4 Model manager

```python
class ModelManager:
    def get(self, key: str, *, load: Callable[[], Any], bytes_hint: int | None = None,
            label: str = "", arch: str | None = None, offload: OffloadPolicy | None = None) -> ModelEntry
    def materialize(self, handle: ModelHandle) -> Any        # rebuild from descriptor if not resident
    @contextmanager
    def use(self, *entries: ModelEntry, device: torch.device | None = None):
        """Pin for the duration of a call: makes room (offloading LRU unpinned entries),
        moves to device according to the entry's memory mode, unpins on exit."""
    def offload(self, key: str, tier: Tier) -> None          # gpu → cpu → mmap
    def unload(self, key: str) -> None
    def trim(self, target_free: int) -> None
    def state(self) -> ModelState
```

`ModelEntry` wraps the live object plus its residency (`gpu | cpu | mmap`), pin count, byte size and an
`OffloadPolicy` (`whole` = model CPU offload: move the whole module on `use`; `sequential` = block-level
group offloading with CUDA streams; `none` = stay on GPU). The `mmap` tier drops the CPU copy and
reloads from the original safetensors file (memory-mapped) on demand.

### 8.5 Worker runtime entry points

`python -m leaxer.worker` (the host launches this), `python -m leaxer.sdk build-manifest <plugin dir>`,
`python -m leaxer.sdk check <plugin dir>` (import + declaration/manifest consistency, no GPU), and
`python -m leaxer.sdk run-node <plugin dir> <node id> --inputs inputs.json --out dir/` (runs one node
outside the app with a fake host; the Python lanes use it to produce real outputs before the
runtime lane lands).


---

## 9. Contract C7 — outputs, manifests, caches

### 9.1 Output records

```rust
pub struct OutputRecord {
    pub job: JobId, pub node: NodePath, pub port: PortName, pub index: u32,   // batch index
    pub path: PathBuf, pub mime: String, pub bytes: u64,
    pub width: Option<u32>, pub height: Option<u32>, pub duration_ms: Option<u64>,
    pub kind: OutputKind,              // saved | preview (temp, session-scoped)
    pub manifest: PathBuf,             // sidecar <file>.leaxer-manifest.json
}
```

Saved outputs go to the configured outputs directory, previews to a session temp directory removed on
exit. Every output has a sidecar manifest; PNG outputs additionally embed it.

### 9.2 Run manifest

```json
{ "format": "leaxer.manifest", "version": 1,
  "job": "…", "created": "2026-…Z", "app": { "version": "0.1.0", "os": "windows-x86_64" },
  "graph": { "...": "resolved graph: overrides applied, every seed Fixed" },
  "seeds": { "n_seed": 1234567 },
  "models": [ { "sha256": "…", "name": "sdxl-vpred.safetensors", "kind": "checkpoint", "arch": "sdxl" } ],
  "plugins": [ { "name": "leaxer.core", "version": "0.1.0", "manifest_hash": "…" } ],
  "workers": [ { "env": "…", "python": "3.13.x", "torch": "2.x+cu…", "device": "<gpu name>", "lock_hash": "…" } ],
  "outputs": [ { "node": "n_save", "port": "file", "index": 0, "file": "leaxer_00012.png", "sha256": "…" } ],
  "timings": { "total_ms": 0, "nodes": { "n_samp": 0 } }, "cache": { "hits": 3, "misses": 5 } }
```

Absolute model paths are never written into manifests (only name + hash), so shared images do not
leak folder layouts.

### 9.3 PNG embedding

SaveImage (Python, Pillow) writes two compressed `iTXt` chunks: `leaxer.manifest` (the manifest JSON)
and `leaxer.graph` (the resolved graph). Dropping a PNG on the app (or `open_document(Png)`, or
`leaxer graph from-png a.png -o g.json`) reads `leaxer.graph` with the Rust `png` crate and opens it as a
new document. The resolved graph is runnable as-is and reproduces the image (fixed seeds).

### 9.4 Side-effect nodes

`effect: { kind, requires_approval }` nodes are never cached and are pruned unless the run request has
`approve_effects: true`; when `requires_approval`, the engine raises an `ApprovalRequest` the user
answers in the app. Each execution gets `idempotency_key = blake3(graph id ‖ node path ‖ input keys)`;
the engine keeps an effects ledger and skips an effect whose key already succeeded. (No prototype node
is a side-effect node; SaveImage is an ordinary output. The mechanism exists for uploads/posts.)

### 9.5 Cache store

- **Memory cache**: `CacheKey → CachedValue` (the `ValueDesc` plus the worker generation it lives in), LRU
  bounded by entry count and by the workers' reported resident bytes. Resident values that fall out are
  `Release`d in their worker.
- **Disk cache** (`cache: disk` nodes, types Image/Mask/Latent/Conditioning/scalars/opaque bundles):
  `<cache dir>/v1/<key[0..2]>/<key>.safetensors` + `.json` meta (type, ValueMeta, created, bytes).
  Written asynchronously after export; size-bounded LRU (default 20 GiB, setting). A disk hit becomes
  an `Import` into the consuming worker.
- Model/Clip/Vae values are cached only as descriptors (they are cheap; the model manager holds the
  weights). Seeds resolved randomly change the key, so "random" runs never hit stale results.

---

## 10. Contract C8 — app IPC, MCP and CLI

### 10.1 App IPC (attach)

- Endpoint: Linux `$XDG_RUNTIME_DIR/leaxer/engine.sock` (fallback `<data dir>/run/engine.sock`, directory
  mode 0700); macOS `<data dir>/run/engine.sock`; Windows named pipe `\\.\pipe\leaxer-engine-<hash of
  user SID>` created with a DACL granting only the current user. Implemented with `interprocess` local
  sockets. No TCP, no ports.
- Defence in depth: the server writes a random 32-byte token to `<data dir>/run/engine.token` (user-only
  permissions); clients present it in the handshake.
- Framing = §7.1. Messages: `Hello { protocol: "leaxer-ipc", version, token }`; `Request { id, call:
  ApiCall }` where `ApiCall` has one variant per `EngineApi` method; `Response { id, result }`;
  `Event(EngineEvent)` after `Subscribe`. `IpcEngine` implements `EngineApi` on top.
- Ownership: the GUI holds `<data dir>/engine.lock` and serves the socket. `leaxer mcp` connects if the
  socket answers (attach: edits appear live in the editor); otherwise it starts a headless `LocalEngine`
  that takes the lock and serves the same socket. When the GUI starts and finds a headless engine, it
  sends `Handover`: the headless engine stops accepting jobs, lets running jobs finish (or the user
  cancels them), saves its open documents to the autosave area, releases the lock and switches itself
  to attach mode; the GUI takes the lock and opens those documents, so the MCP session continues
  against the GUI without the agent noticing more than a short pause.

### 10.2 MCP server (`leaxer mcp`, rmcp over stdio)

Implemented as a hand-written `ServerHandler` (`list_tools`/`call_tool`) rather than only the
`#[tool]` macros, because recipe tools are dynamic. Static tools:

| tool | input (JSON Schema summary) | result |
|---|---|---|
| `search_nodes` | `{ query: string, category?: string, accepts?: type string, produces?: type string, limit?: int }` | node summaries: full type id, title, category, port signatures |
| `describe_node` | `{ type: string }` | full `NodeSpec` incl. defaults, constraints, docs |
| `list_documents` | `{}` | open documents (id, title, path, revision, dirty) |
| `open_graph` | `{ path?: string, new_title?: string }` | `{ doc }` |
| `get_graph` | `{ doc?: string, include_layout?: bool }` | `{ doc, revision, graph }` (active document by default) |
| `edit_graph` | `{ doc?: string, base_revision?: int, label?: string, ops: EditOp[] }` (same serde as Rust) | `{ revision, id_map, created, diagnostics }` or a structured `EditError` |
| `validate_graph` | `{ doc?: string, graph?: object }` | `{ ok, diagnostics }` |
| `save_graph` | `{ doc?: string, path?: string }` | `{ path }` |
| `run` | `{ doc?: string, graph?: object, inputs?: object, targets?: string[], count?: int, wait?: bool }` | `{ job_id }`, or the final status when `wait` |
| `job_status` | `{ job_id: string, wait?: bool, timeout_s?: int }` | `JobSnapshot` (per-node states, progress, errors) |
| `get_outputs` | `{ job_id: string, thumbnails?: bool, max_side?: int }` | image content blocks (PNG thumbnails ≤ `max_side`, default 512) + JSON text with paths, mime, size, manifest paths |
| `list_models` | `{ kind?: string, arch?: string, query?: string }` | name, kind, arch, size, sha256 (if hashed), display path |

- Progress: when a `run` (with `wait`) or `job_status` (with `wait`) request carries a progress token
  (`context.meta.get_progress_token()` [src]), engine `NodeProgress` events are forwarded with
  `context.peer.notify_progress(ProgressNotificationParam { progress, total, message })` [src]; client
  cancellation (`context.ct` [src]) cancels the job.
- **Recipe tools**: every document in the recipes folder with `meta.recipe.publish = true` and a
  non-empty interface becomes tool `recipe_<slug>`. Its input schema is generated from the interface:
  `Int`/`Float` → number with min/max, `String` with choices → enum, `Bool`, `Seed` → integer or
  `"random"`, `Image`/`File` → path string, `ModelFile` → enum of matching registry entries. Calling it
  runs the recipe and waits, returning like `get_outputs`. Folder changes trigger
  `notify_tool_list_changed` [src].
- **Risky actions** (model downloads, plugin/env installs, side-effect nodes, loading pickle-based model
  files): the tool call raises an `ApprovalRequest`; in attach mode the app shows it and the call waits
  (timeout → denied); headless, they are denied with a message explaining how to approve in the app.
- Errors meant for the agent are returned as `CallToolResult::error` content, not protocol errors (rmcp
  documents that protocol errors are shown opaquely [src]).

### 10.3 CLI (`leaxer` binary, `clap`)

```
leaxer                                    start the GUI
leaxer run <graph> [--input name=value]… [--set <node>:<port>=<json>]… [--targets n1,n2]
                   [--count N] [--out DIR] [--cache use|refresh|off] [--json] [--attach | --headless]
leaxer validate <graph> [--json]
leaxer mcp [--attach-only | --headless]
leaxer nodes list [--json] | leaxer nodes describe <type>
leaxer models scan | list [--kind K] [--json] | hash <file>
leaxer env status | sync [<plugin>] | shell <env>
leaxer graph migrate <in> [-o out] | graph from-png <png> -o <out>
```

`run` prints a progress line per node on stderr (or JSON-lines `EngineEvent`s on stdout with `--json`)
and the output paths at the end. Exit codes: 0 success, 1 run failed, 2 validation errors, 3 cancelled
(Ctrl-C cancels the job, a second Ctrl-C kills workers), 4 usage error. `--attach` submits to the running
app's queue (outputs appear in its gallery); default is attach-if-running, else headless.

### 10.4 Approvals

```rust
pub struct ApprovalRequest { pub id: ApprovalId, pub kind: ApprovalKind, pub summary: String,
                             pub details: serde_json::Value, pub origin: Origin }
pub enum ApprovalKind { Download { url_or_repo: String, bytes: Option<u64> }, InstallPlugin { name: String },
                        SyncEnvironment { env: EnvId }, SideEffect { node: String, kind: String },
                        LoadUnsafeModel { name: String, sha256: String } }
pub enum ApprovalDecision { Approved { remember: bool }, Denied { reason: Option<String> } }
```

"Remember" approvals persist per (kind, subject hash) — e.g. a detector `.pt` file approved once is not
asked again.


---

## 11. Execution and scheduling (`leaxer-runtime`)

### 11.1 Jobs and the queue

`JobQueue` holds `RunRequest`s (FIFO within priority). A job is compiled when it reaches the head
(so it sees the latest seed state and model index), then executed by the executor. GPU jobs run one at
a time; a job made only of Rust nodes (or fully cached) runs immediately alongside. `count: N` enqueues N
jobs with `run_index = 0..N`. Job states: `Queued → Compiling → Running → Succeeded | Failed | Cancelled`;
node states: `Queued, Cached, Running{step,total}, Done{ms}, Failed{error}, Skipped`.

### 11.2 Placement and co-location

- Rust nodes run in-process on a blocking thread pool (`tokio::task::spawn_blocking`).
- Python nodes run in the worker of the environment their plugin belongs to. Because all GPU node
  families in the prototype (core pack, detect plugin) share the `torch` environment group, a whole
  loader → encode → sample → decode → detail chain lands in **one worker** and tensors never leave the
  GPU — the Windows rule (no CUDA IPC) holds by construction.
- When a chain would span environments (product scope: a WSL2 or native node in the middle), the
  scheduler inserts an export/import pair on that edge only, and records it in the job log; `chain:
  true` nodes whose producers sit in another worker trigger a warning diagnostic at compile time.
- Multiple `ImplSpec`s: pick the highest-priority implementation whose worker kind is available on this
  platform (e.g. a native ncnn upscaler on a machine without the Python env).

### 11.3 Executor

An actor per job drives the plan:

1. Ready set = plan nodes whose inputs are available. On readiness, probe the memory cache, then the
   disk cache (a disk hit is "available", imported lazily into the consumer's worker).
2. Dispatch Rust nodes immediately; enqueue worker nodes on their worker's run queue.
3. Regions: `Map` instantiates the body per element (elements share upstream values and are ordinary
   tasks, so the scheduler may interleave them); `Loop` instantiates iteration k+1 when k finishes;
   `If` evaluates `cond` then instantiates one body; `Retry` instantiates attempt k with seed+k, checks
   `accept`, stops or continues.
4. On `Result`: record values, update cache, mark consumers ready, `Release` values whose last consumer
   finished and that are not memory-cached.
5. On `Failed`: fail the job (cancel its other running tasks), keep completed results in cache so the
   re-run resumes from the failure point.

### 11.4 Worker run-queue ordering (model-swap minimisation)

Each worker executes one task at a time. When the worker is free, the next task is the ready task with
the best score:

1. **Chain continuation**: consumes a value produced by the task that just finished (keeps hot tensors
   and the current model in VRAM).
2. **Resident models**: all models in `resources.models` are already on GPU per the last `ModelState`.
3. **Same model set as the current one**: avoids a swap even if not yet resident.
4. Depth-first towards an output (finishes images early, frees intermediates, makes previews arrive).
5. Job priority, then FIFO.

With map regions and mixed families (e.g. ten prompts through a FLUX base pass then an SDXL detail
pass) rule 3 naturally runs all FLUX elements before swapping to SDXL, because intermediates (latents,
images) are small. While the GPU runs, the scheduler sends `Prefetch { tier: cpu }` for the next distinct
model set so the swap is a host→device copy, not a disk read.

### 11.5 VRAM and memory policy

- Workers report `ModelState` (VRAM total/free, resident models). Node specs give model inputs; the
  registry gives model file sizes; `vram_hint_mb` adds activations.
- Before dispatching a GPU task whose estimate exceeds free VRAM, the scheduler sends `TrimVram` to
  that worker (and to any other worker holding the GPU lease — only one worker executes GPU tasks at a
  time; switching the lease trims the previous holder first).
- `memory_mode = auto`: the worker picks `gpu` if weights + activations fit, else `model_offload`, else
  `sequential_offload`; text encoders go to CPU first when that alone makes room.
- `OutOfMemory` in auto mode is retried once with the next more conservative mode before failing.

### 11.6 Cancellation

`cancel(job)`: queued tasks are dropped; running worker tasks get `Cancel` (§7.5); Rust tasks check a
`CancellationToken` between items. The job ends `Cancelled` only after every task acknowledged or its
worker was killed. Already-produced values stay cached.

### 11.7 Logs and events

`tracing` everywhere; a subscriber layer feeds a bounded ring buffer (log console) and `EngineEvent::Log`.
Worker stderr lines are tagged `worker:<env>`; `Log` frames keep their level and task.

---

# Leaxer prototype — design proposal: experience first

Status: proposal (one of three independent architect proposals). Binding input: [REQUIREMENTS.md](../../REQUIREMENTS.md).
Section numbers in the form "R§7" refer to that document.

This proposal starts from the person who opens a node-graph tool every day to make images, and asks what
would make them switch. Every architectural choice below is traced back to something that person sees,
touches or stops worrying about. The architecture is still complete: crates, contracts, execution, the
Python worker and SDK, every node in R§7, every UI item in R§8, MCP and CLI, Windows, and a build plan.

Contents

1. The switch test: what the daily user gets
2. Crate and package layout
3. Contracts (types, graph format, edit operations, manifests, worker protocol, control protocol)
4. Compile, execution and scheduling
5. Python worker, SDK and the core node pack
6. UI architecture
7. MCP and CLI
8. Windows considerations
9. Build plan
10. Verification notes (what was checked against source, what was not)
11. Risks

---

## 1. The switch test: what the daily user gets

A user who already has a working ComfyUI setup switches only if Leaxer is clearly better at the loop they
repeat hundreds of times a day: *tweak → run → look → compare → keep or tweak again*. The design targets
these concrete improvements and treats each one as a requirement on the architecture.

| Daily friction | Leaxer answer | Architectural consequence |
| --- | --- | --- |
| A wire to the wrong model family only fails at run time, deep in a traceback | Sockets are typed by architecture (`Model<sdxl>` vs `Model<flux1>`); a wrong wire never snaps | Parametric port types with type variables; architecture known from the model registry before Python starts (3.1, 3.6) |
| "Which of these 400 files is v-pred? Which LoRA is LoCon? Is this a FLUX fp8 or GGUF?" | The model browser shows architecture, prediction type, precision and adapter kind as badges, from file headers | Rust header parsing for safetensors and GGUF, hash cache keyed by path+size+mtime (3.6) |
| Re-running a 6-node change re-runs everything, or the cache is invisible | Each node shows "cached", its last duration, and a live progress line; only changed nodes run | Merkle cache keys in the core; per-node state events (4.4) |
| Comparing two results means two windows or a file browser | Output viewer with A/B wipe, side by side, difference and a manifest diff ("seed 1234 → 1240, cfg 5 → 4.5") | Every output has a manifest; the viewer diffs manifests (6.9) |
| The queue is a list of ids | Queue shows graph name, live node, step, ETA, per-node timings; cancel is reliable | Worker-side cooperative cancel + supervised kill fallback (4.6) |
| Losing a workflow | Drop any output PNG back in; the exact graph, seeds and model hashes come back | PNG iTXt embedding of manifest + graph (3.9) |
| Batch item 3 was the good one but cannot be reproduced alone | Each batch item has its own recorded seed; "reuse this seed" reproduces exactly | Per-item CPU noise generation (5.6) |
| An agent "helped" and now nobody knows what changed | Agent edits appear live, are highlighted, labelled in undo history and undoable | Edit operations are the only write path, carry an origin, and stream change sets (3.4) |
| Out of VRAM on a FLUX run is a crash | The node turns red with "Out of memory at 1536×1536 — switch FLUX to model offload?" and a one-click fix | Typed error kinds with hints and suggested edit operations (3.7, 6.12) |
| Sharing a workflow with someone else means "install these 9 custom node packs" | Static plugin manifests, one locked environment per compatible plugin set, app mode forms for non-graph users | Plugin manifests + uv lockfiles + graph interface (3.5, 5.1, 6.11) |

Experience principles that the rest of this document applies:

- **Direct manipulation is never eased or delayed.** Pan, zoom, drags, the compare wipe and sliders follow
  the pointer exactly (motion token `None`); only hover, popups and status transitions animate.
- **Errors live where the problem is.** A bad link is a red socket, a missing model is a warning badge on
  its loader with a "Locate" action, a failed node is a red card with its message. Modal dialogs are only
  for approvals.
- **The preview never disagrees with the commit.** Wire snapping, insert-on-link and drop targets ask the
  same core function the edit operation uses.
- **Nothing is lost.** Every edit is undoable, the document autosaves to a recovery file, queued jobs run a
  snapshot, and outputs carry their full recipe.
- **Familiar where familiarity is free.** Socket hues follow the associations ComfyUI users already have
  (model violet, CLIP gold, VAE red, conditioning orange, latent magenta, image blue, mask green), the
  Ctrl+Enter queue shortcut, dragging a connected input picks the wire up, releasing a wire on empty canvas
  opens a filtered search. Image tensors use the same `[B,H,W,C]` float layout so node authors feel at home.

---

## 2. Crate and package layout

One Cargo workspace, one Python package, one plugin directory. Every file stays under 700 lines; the
module lists below are sized with that in mind.

~~~text
leaxer/
├─ Cargo.toml                      workspace; edition 2024; shared lints
├─ crates/
│  ├─ leaxer-types/                ids, PortType + Arch, Value, NodeDef / manifest schema, widget hints
│  ├─ leaxer-core/                 graph document, edit ops, undo/redo, selection, validation, typing,
│  │                               compiler (prune, fold, seeds, Merkle keys), Rust primitive nodes,
│  │                               output manifest model, migrations
│  ├─ leaxer-protocol/             worker protocol + control protocol messages (serde + schemars),
│  │                               length-prefixed msgpack framing, schema export
│  ├─ leaxer-registry/             model folders, safetensors/GGUF header readers, architecture
│  │                               detection, hashing service, SQLite index
│  ├─ leaxer-engine/               job queue, scheduler, value store + caches, worker supervisor,
│  │                               uv environment manager, output store, control-flow runtime
│  ├─ leaxer-host/                 the Host trait: one facade over core+engine used by UI, CLI, MCP;
│  │                               LocalHost (in-process) and RemoteHost (attached over local socket);
│  │                               ControlServer (the app side of the local socket)
│  ├─ leaxer-ui/                   GPUI app via gpui-kit: tokens, theme, shell, canvas, panels
│  ├─ leaxer-mcp/                  rmcp stdio server built on leaxer-host
│  └─ leaxer/                      the one binary: `leaxer` (GUI), `leaxer run`, `leaxer mcp`,
│                                  `leaxer schema`, `leaxer models`
├─ protocol/
│  ├─ worker.schema.json           generated from leaxer-protocol, committed: THE protocol contract
│  └─ plugin-manifest.schema.json  generated from leaxer-types, committed
├─ python/
│  └─ leaxer-sdk/                  pure-Python SDK + worker runtime (package `leaxer_sdk`)
│     ├─ leaxer_sdk/_proto.py      generated from worker.schema.json (committed)
│     ├─ leaxer_sdk/{node.py, ctx.py, types.py, handles.py, models/, worker/, manifest.py}
│     └─ tools/gen_proto.py        schema → _proto.py generator
├─ plugins/
│  └─ core/                        the built-in node pack, an ordinary plugin
│     ├─ leaxer-plugin.json        static manifest (generated by the SDK from decorators, committed)
│     ├─ pyproject.toml, uv.lock
│     ├─ leaxer_core_nodes/        Python implementations (sdxl/, flux/, sampling/, image/, mask/, …)
│     ├─ configs/                  local model configs (no gated downloads; see 5.8)
│     ├─ assets/                   tokenizer files with their licenses
│     ├─ subgraphs/                composite nodes defined as graphs (Face Detailer)
│     └─ templates/                starter graphs shown on the start screen
├─ assets/fonts/                   Inter + Geist Mono (OFL), with licenses
├─ assets/icons/                   vendored icon subset with provenance + license
└─ docs/                           REQUIREMENTS.md, design/, protocol notes
~~~

Dependency direction (no cycles): `types ← core ← protocol ← registry ← engine ← host ← {ui, mcp} ← leaxer`.
`leaxer-core` has no async runtime and no I/O beyond (de)serialisation, so the UI, the CLI and the MCP
server all use the same document logic. Only `leaxer-ui` depends on `gpui-kit` (and only on `gpui-kit`; GPUI
is reached as `gpui_kit::*`, never added directly). Switching UI toolkits means rewriting `leaxer-ui` only.

Key third-party crates (all permissive): `serde`, `serde_json`, `rmp-serde`, `schemars`, `blake3`, `sha2`
(asm feature), `rusqlite` (bundled), `memmap2`, `image` + `png`, `fast_image_resize`, `tokio` (engine and
MCP only), `interprocess` (local sockets / named pipes), `rmcp` 3.13 (`server`, `macros`, `schemars`),
`directories`, `keyring`, `trash`, `rand_chacha`, `smol_str`, `thiserror`, `tracing`.

Runtime data locations (via `directories`): config (`config.toml`, layouts, keymap), data (`python/` uv-managed
interpreters, `e/<8hex>/` environments — deliberately short for MAX_PATH, `cache/`, `outputs/`,
`registry.sqlite`, `outputs.sqlite`, `recovery/`). In development, `LEAXER_DEV=1` (or running from the repo)
redirects config and data into the gitignored `.leaxer-dev/` folder; model folders come from
`.leaxer-dev/config.toml` or `LEAXER_MODEL_DIRS`. Nothing machine-specific is ever tracked.

---

## 3. Contracts

Contracts are Rust types in `leaxer-types` / `leaxer-protocol` with `serde` and `schemars` derives. The
generated JSON Schemas under `protocol/` are committed and are the single cross-language definition; the
Python SDK's `_proto.py` is generated from them. `leaxer schema check` regenerates and diffs (a one-command
consistency check, not a test suite). Every protocol frame carries `protocol: u32` and the worker's
`Ready` reports the schema hash it was generated from; a mismatch fails the worker start with
"SDK is out of date with this Leaxer build".

### 3.1 Identifiers, architectures and port types

~~~rust
/// Stable, human-readable node id, unique within one graph: "sampler_2", "ckpt".
/// Agents read and write these; paste renames on collision.
pub struct NodeId(SmolStr);
pub struct PortName(SmolStr);                 // "positive", "latent", "in_3"
/// "core@1.2/Sampler" — package, semver major.minor, type name.
pub struct NodeTypeId { pub pkg: SmolStr, pub version: (u16, u16), pub name: SmolStr }

/// Model families. Open-ended so new families need no core change.
pub struct Arch(SmolStr);                      // "sdxl", "flux1", "sd15", …
pub enum ArchExpr {
    Concrete(Arch),
    Var(SmolStr),                              // "$A": unified across one node's ports
    Of(PortName),                              // architecture of the model file chosen on this input
    Unknown,                                   // not yet known (file still hashing): compatible, flagged
}

pub enum PortType {
    Model(ArchExpr), Clip(ArchExpr), Vae(ArchExpr),
    Conditioning(ArchExpr), Latent(ArchExpr),
    Image, Mask, Int, Float, String, Bool, Seed,
    List(Box<PortType>),
    Opaque(SmolStr),                           // "core.upscale_model", "core.segs", "core.crop", …
    File(Mime),                                // "image/png", "application/x-cube", "*/*"
    Audio, Video,                              // declared; viewers arrive with the media types (R§3)
    Enum(SmolStr),                             // closed string set; choices live in the PortDef
    Var(SmolStr),                              // "$T" for generic nodes (Switch, ListIndex, If)
}
~~~

Compatibility (`leaxer_core::typing::can_connect(from: &PortType, to: &PortType, env) -> Connectable`):

- Same constructor and unifiable architectures (`sdxl`≠`flux1` is rejected at edit time).
- Coercions: `Int → Float`, `Int → Seed`, `Seed → Int`, `Enum → String`, `Image → Mask` is *not* implicit
  (an explicit "Image to Mask" node keeps intent visible).
- Auto-map: `List<T>` into a `T` input is accepted with `Connectable::Maps`; the node then runs once per
  item and its outputs become `List<…>` (shown with the list socket shape). A batch is a tensor dimension
  inside `Image` / `Latent`, never a `List`.
- `Connectable` is `Exact | Coerces(Coercion) | Maps | No(Reason)`; the canvas uses the variant to rank snap
  candidates and to explain refusals in a tooltip ("FLUX model cannot feed an SDXL sampler").

Architecture-of: a loader's output `Model(Of("ckpt"))` resolves through the registry record of the chosen
file, so a FLUX file in a checkpoint loader immediately makes its outgoing wires and downstream sockets
FLUX-typed. Model-type attributes that do not change compatibility (prediction `eps|v|v_ztsnr`, FLUX
`dev|schnell`, precision) travel as model attributes, not as type parameters.

### 3.2 Values

~~~rust
pub enum Value {
    Int(i64), Float(f64), Bool(bool), String(String),
    Seed(SeedSpec),
    Enum(SmolStr),
    Model(ModelRef),                           // content-addressed model reference
    File(FileRef),                             // input images, LUTs, bank files
    Color([f32; 4]),
    Curve(Vec<[f32; 2]>),                      // monotone control points 0..1
    MaskStrokes(Vec<Stroke>),                  // mask painter document (vector, re-rasterised)
    List(Vec<Value>),
    Null,
}
pub struct SeedSpec { pub mode: SeedMode, pub value: u64 }   // mode: Fixed | Random | Increment
pub struct ModelRef { pub sha256: Option<Hash32>, pub name: String, pub kind: ModelKind,
                      pub source: Option<ModelSource> }       // source: URL/repo for future downloads
pub struct FileRef  { pub path: String, pub sha256: Option<Hash32> }
~~~

A `ModelRef` resolves by hash first, then by name within its kind; a hash that resolves to a different
path than last time is silent; a name-only match with a different hash is a warning ("different file
than the one this graph was made with").

### 3.3 Graph document (one format for editor, engine, CLI and MCP)

~~~json
{
  "format": "leaxer.graph/1",
  "id": "01JF…",
  "meta": { "name": "SDXL portrait", "description": "", "created_with": "leaxer 0.1.0" },
  "plugins": { "core": "1.0.0" },
  "nodes": {
    "ckpt":     { "type": "core@1.0/CheckpointLoader",
                  "inputs": { "ckpt": { "const": { "model": { "sha256": "…", "name": "sdxl-vpred.safetensors", "kind": "checkpoint" } } } } },
    "pos":      { "type": "core@1.0/TextEncode",
                  "inputs": { "clip": { "link": ["ckpt", "clip"] }, "text": { "const": "a lighthouse at dusk" } } },
    "sampler":  { "type": "core@1.0/Sampler",
                  "inputs": { "model": { "link": ["lora_1", "model"] },
                              "seed": { "const": { "seed": { "mode": "random", "value": 1234 } } },
                              "steps": { "const": 28 } },
                  "mode": "normal", "title": null }
  },
  "subgraphs": { "face_fix": { "interface": { … }, "nodes": { … } } },
  "interface": {
    "inputs":  [ { "name": "prompt", "label": "Prompt", "target": ["pos", "text"], "widget": "prompt" } ],
    "outputs": [ { "name": "image", "label": "Image", "source": ["save", "image"] } ]
  },
  "layout": {
    "nodes":    { "sampler": { "x": 640, "y": 96, "w": 240, "collapsed": false } },
    "reroutes": { "r1": { "x": 520, "y": 300, "source": ["ckpt", "model"] } },
    "routes":   { "sampler.model": ["r1"] },
    "frames":   { "f1": { "title": "Hires fix", "label": 3, "rect": [600, 40, 900, 420] } },
    "viewport": { "x": 0, "y": 0, "zoom": 1.0 }
  },
  "runtime": { "seed_counters": { "sampler.seed": 1240 } }
}
~~~

- Every input is either `{"const": value}` or `{"link": [node, port]}`; an absent input means the manifest
  default. There is no widget-versus-input split: every widget row has a socket.
- `layout` and `runtime` are ignored by the compiler and excluded from cache keys and from graph identity
  hashes. Reroutes are pure layout: a link is still `link: [ckpt, model]` and `routes` only says which
  reroute dots its wire passes through, so a reroute can never change semantics and agents may ignore them.
- Frames are visual groups (title, label colour index into the label palette, rectangle; membership is
  computed by containment when the frame is dragged). Functional grouping is a subgraph (3.4 `Collapse`).
- Subgraphs are functions: a typed `interface` plus nodes. A node whose type is `graph:face_fix` calls one.
  Packs can ship subgraphs as ordinary node types (the Face Detailer, 5.10).
- Versioned node types migrate on load through declarative per-version migrations in the manifest
  (rename input, set default, drop input, retype with a conversion); the migrated document is marked
  dirty and the inspector shows "Upgraded from core@1.0" on affected nodes.

### 3.4 Edit operations, transactions, undo, selection

The core owns the document and the only way to change it is an `EditOp`. The UI, MCP, CLI `--set`, paste
and migrations all produce `EditOp`s.

~~~rust
pub enum EditOp {
    AddNode    { id: Option<NodeId>, ty: NodeTypeId, inputs: BTreeMap<PortName, Input>,
                 at: Option<Point>, title: Option<String> },
    RemoveNodes{ ids: Vec<NodeId>, heal: bool },          // heal = dissolve: reconnect through when types allow
    SetInput   { node: NodeId, port: PortName, input: Input },   // Input = Const(Value) | Link(OutRef)
    Connect    { from: OutRef, to: InRef },               // sugar for SetInput(Link)
    Disconnect { to: InRef },                             // back to the default constant
    InsertOnLink { ty: NodeTypeId, link: InRef, at: Point }, // best-matching ports, one op
    MoveNodes  { moves: Vec<(NodeId, Point)> },
    ResizeNode { id: NodeId, width: f32 },
    SetMode    { ids: Vec<NodeId>, mode: NodeMode },      // Normal | Bypass | Mute
    SetTitle   { id: NodeId, title: Option<String> },
    SetCollapsed { ids: Vec<NodeId>, collapsed: bool },
    AddReroute { id: Option<RerouteId>, at: Point, source: OutRef, routes: Vec<InRef> },
    MoveReroutes { moves: Vec<(RerouteId, Point)> },
    RemoveReroutes { ids: Vec<RerouteId> },
    SetFrame   { id: Option<FrameId>, frame: Option<Frame> },      // add / update / remove
    Collapse   { ids: Vec<NodeId>, name: String },        // selection → subgraph + call node ("group")
    Expand     { id: NodeId },                            // call node → inlined nodes ("ungroup")
    SetInterface { interface: GraphInterface },           // app-mode / recipe inputs and outputs
    SetMeta    { meta: GraphMeta },
    Upgrade    { id: NodeId, to: NodeTypeId },            // explicit version migration
}

pub struct Transaction {
    pub ops: Vec<EditOp>,
    pub label: String,                 // "Connect ckpt.model → sampler.model", "Agent: add hires fix"
    pub origin: Origin,                // User | Agent { client: String } | Cli | System
    pub coalesce: Option<CoalesceKey>, // widget scrubs and drags merge into one undo step
    pub expect_rev: Option<u64>,       // optimistic concurrency for agents
}

pub struct Applied {
    pub rev: u64,                      // document revision after the transaction
    pub inverse: Vec<EditOp>,          // what undo replays
    pub changes: ChangeSet,            // fine-grained invalidation for UI and MCP
    pub created: BTreeMap<TempId, NodeId>, // agent temp ids ("$s") → real ids
    pub warnings: Vec<Diagnostic>,
}

pub struct ChangeSet {
    pub nodes_added: Vec<NodeId>, pub nodes_removed: Vec<NodeId>,
    pub inputs_changed: Vec<InRef>, pub layout_changed: Vec<LayoutKey>,
    pub interface_changed: bool, pub types_changed: Vec<NodeId>, // re-inferred socket types
}

impl Document {
    pub fn apply(&mut self, tx: Transaction, cat: &Catalog, reg: &dyn ModelTypes) -> Result<Applied, EditError>;
    pub fn undo(&mut self) -> Option<Applied>;
    pub fn redo(&mut self) -> Option<Applied>;
}
~~~

Rules that make the UX possible:

- **Atomic and validated.** A transaction applies all ops or none. Validation runs per op (ports exist,
  `can_connect`, no cycles outside loop bodies, interface targets exist). Refusals return a typed
  `EditError` with a sentence the UI shows in the status line and MCP returns verbatim.
- **Gestures commit once.** Dragging nodes, reroutes and frames, resizing and wire dragging are transient
  UI state; one `MoveNodes`/`Connect` is committed on release. Esc discards the transient state: nothing to
  undo because nothing happened.
- **Scrubs coalesce.** Slider drags and number-field wheel bursts carry a `CoalesceKey(node, port, gesture
  id)`; consecutive transactions with the same key replace the previous undo entry.
- **Selection lives in the core, outside undo.** `Selection { nodes, reroutes, frames, primary }` per
  session. Undo restores the selection that existed before the undone transaction (so undoing a paste
  selects nothing new, undoing a delete reselects the restored nodes). Agents may set selection to point
  the user at what they changed.
- **Change sets, not reloads.** The UI invalidates only the affected cards, sockets and wires;
  `types_changed` updates socket colours when an architecture variable resolves.
- **One history, labelled by origin.** Agent transactions sit in the same undo stack labelled
  "Agent: …"; the user can undo them like any edit. An agent call with `expect_rev` that is stale gets
  `EditError::Conflict { current_rev }` and re-reads.
- **Recovery.** Every applied transaction marks the document dirty; a debounced writer stores
  `recovery/<graph-id>.json` every few seconds; on start, unsaved recovery files are offered back.

### 3.5 Plugin manifest and node definitions

The manifest is static JSON so the app lists, type-checks and renders every node without Python.

~~~rust
pub struct PluginManifest {
    pub name: SmolStr, pub version: semver::Version, pub sdk: SmolStr,       // "leaxer-sdk>=0.1,<0.2"
    pub worker: WorkerKind,              // Python | Native | Wsl2 | ComfyCompat (only Python implemented)
    pub env: EnvSpec,                    // pyproject + uv.lock paths, python ">=3.12,<3.14", torch channel
    pub nodes: Vec<NodeDef>,
    pub subgraphs: Vec<SubgraphDef>,     // composite nodes shipped as graphs
    pub templates: Vec<TemplateDef>,
    pub source_hash: Hash32,             // hash of the decorator sources; stale-manifest warning
}

pub struct NodeDef {
    pub id: NodeTypeId,                  // core@1.0/Sampler
    pub display: String, pub category: String, pub keywords: Vec<String>,
    pub description: String,             // markdown, shown in inspector and describe_node
    pub inputs: Vec<PortDef>, pub outputs: Vec<OutputDef>,
    pub variadic: Option<Variadic>,      // { prefix: "in", ty, min, max }: "+" rows grow as you connect
    pub exec: Exec,                      // Rust(PrimitiveId) | Worker { entry: "leaxer_core_nodes.sampling:sampler" }
    pub resources: Resources,
    pub caching: Caching,                // Memory | MemoryAndDisk | Never
    pub side_effect: bool,               // never cached; runs only on approved outputs; idempotency key
    pub preview: PreviewKind,            // None | Latent | Image
    pub output_node: bool,               // Save/Preview: roots for pruning
    pub migrations: Vec<Migration>,
}

pub struct PortDef {
    pub name: PortName, pub label: String, pub ty: PortType,
    pub default: Option<Value>, pub optional: bool, pub advanced: bool, pub lazy: bool,
    pub widget: WidgetHint, pub tooltip: String,
}

pub enum WidgetHint {
    Slider { min: f64, max: f64, step: f64, soft_max: Option<f64> },
    Number { min: Option<f64>, max: Option<f64>, step: f64, decimals: u8, unit: Option<String> },
    Text, Prompt { syntax: PromptSyntax },          // multiline prompt with weighting highlight
    Select { choices: Vec<Choice>, by_arch: BTreeMap<Arch, Vec<SmolStr>> },
    Toggle, Seed, Color { alpha: bool }, Image, MaskPainter { over: PortName },
    Curve, FilePicker { mimes: Vec<Mime>, folder_kind: Option<SmolStr> },
    ModelPicker { kinds: Vec<ModelKind>, arch: Option<ArchExpr> },
    LinkOnly,                                      // tensor-like ports: socket only
}

pub struct Resources {
    pub models: Vec<PortName>,           // inputs that carry model handles (for swap-aware scheduling)
    pub device: Device,                  // Gpu | Cpu | Any
    pub vram: VramEstimate,              // { base_mb, per_megapixel_mb, per_batch_mb }
    pub chain: ChainHint,                // Gpu chain member: co-locate with neighbours
}
~~~

Plugins cannot ship UI code; the widget set above is the whole vocabulary (R§4). `Select.by_arch` lets
the sampler show only the samplers valid for the connected model family.

### 3.6 Model registry records

~~~rust
pub struct ModelRecord {
    pub path: PathBuf, pub folder: FolderId, pub size: u64, pub mtime_ns: i128,
    pub fingerprint: Hash32,             // blake3(size ‖ first 1 MiB ‖ last 1 MiB): instant identity
    pub sha256: Option<Hash32>,          // full hash, computed in the background
    pub kind: ModelKind,                 // Checkpoint | DiffusionModel | Vae | Lora | TextEncoder |
                                         // UpscaleModel | Detector | Sam | Lut | Wildcards | Other
    pub arch: ArchVerdict,               // Supported(Arch) | Unsupported { family_guess, reason } | Unknown
    pub attrs: ModelAttrs,               // prediction, flux variant, precision (bf16/fp16/fp8_e4m3fn/
                                         // fp8_e5m2/gguf Q8_0/Q4_K_S…), components present (unet/clip/vae),
                                         // vae encoder present, lora adapter kinds (lora/locon/loha/lokr),
                                         // lora targets (unet/te1/te2/transformer), trained tags (metadata)
    pub format: FileFormat,              // Safetensors | Gguf | Pickle (flagged unsafe) | Other
}
~~~

The registry exposes `ModelTypes` to the core (`fn arch_of(&ModelRef) -> ArchExpr`) so typing never waits on
I/O: unknown files type as `Unknown` and re-type when their record arrives (a `types_changed` change set).

### 3.7 Worker protocol (Rust ⇄ Python, framed msgpack over stdio)

Framing: `u32` little-endian length + one msgpack map (named fields, `rmp_serde::to_vec_named`). Frames above
256 MiB are refused; bulk tensors move through shared memory or files, never through frames. The worker
duplicates its original stdout file descriptor for the protocol and then points fd 1 at stderr, so a stray
`print` or C-level write can never corrupt framing. stderr lines become log records.

~~~rust
#[serde(tag = "t", rename_all = "snake_case")]
pub enum HostMsg {
    Hello    { protocol: u32, worker_id: String, env_id: String, plugins: Vec<PluginLoad>,
               settings: WorkerSettings },          // device, memory mode, cache dir, preview limits
    Execute  { job: JobId, tasks: Vec<TaskSpec>, preview: PreviewSpec },   // a whole co-located chain
    Cancel   { job: JobId },
    Release  { handles: Vec<HandleId> },            // host-side cache eviction
    Export   { handle: HandleId, to: ExportTarget },// Shm { name, bytes } | File { path, format }
    Import   { handle: HandleId, ty: PortType, from: ShmRef },   // cross-worker transfer
    Models   { op: ModelOp },                       // Unload { sha256 } | UnloadAll | Pin | Offload { tier }
    Status,
    Shutdown { grace_ms: u32 },
}

pub struct TaskSpec {
    pub task: TaskId, pub node: NodeId, pub impl_id: SmolStr,     // "leaxer_core_nodes.sampling:sampler"
    pub inputs: BTreeMap<PortName, InValue>,
    pub bindings: BTreeMap<SmolStr, Arch>,          // resolved type variables ($A = sdxl)
    pub cache_key: Hash32, pub retain: bool,        // keep outputs as handles for later reuse
    pub context: TaskContext,                       // resolved seeds, batch index, manifest JSON for Save
}
pub enum InValue {
    Const(Value),
    Handle(HandleId),                               // a value already resident in this worker
    Upstream { task: TaskId, port: PortName },      // produced earlier in this same Execute
    Model(ModelArg),                                // { sha256, path, kind, arch, attrs }
}

#[serde(tag = "t", rename_all = "snake_case")]
pub enum WorkerMsg {
    Ready      { protocol: u32, schema_hash: String, python: String, torch: Option<String>,
                 devices: Vec<DeviceInfo>, impls: Vec<SmolStr> },
    Started    { job: JobId, task: TaskId },
    Progress   { job: JobId, task: TaskId, step: u32, total: u32, message: Option<String>,
                 preview: Option<PreviewFrame> },   // ≤ 256 px RGB8, throttled
    Done       { job: JobId, task: TaskId, outputs: BTreeMap<PortName, OutValue>, stats: TaskStats },
    Failed     { job: JobId, task: TaskId, error: NodeError },
    JobEnd     { job: JobId, outcome: Outcome },    // Completed | Cancelled | Failed
    Models     { loaded: Vec<LoadedModel>, vram: VramInfo },   // after every change
    Log        { level: Level, message: String, job: Option<JobId>, task: Option<TaskId> },
    Heartbeat  { busy: bool },                      // from a side thread every 2 s
    Exported   { handle: HandleId, result: Result<ExportInfo, String> },
}

pub enum OutValue {
    Scalar(Value),
    Handle { id: HandleId, ty: PortType, summary: TensorSummary },   // shape, dtype, bytes
    File   { path: String, mime: Mime, width: Option<u32>, height: Option<u32> },
}
pub struct NodeError {
    pub kind: ErrorKind,     // Validation | MissingModel | UnsupportedModel | OutOfMemory | Cancelled |
                             // EnvMissingPackage | Exception
    pub message: String, pub traceback: Option<String>,
    pub hint: Option<String>,                       // "Switch this loader's memory mode to Model offload"
    pub fix: Option<SuggestedFix>,                  // edit ops the UI can apply with one click
}
pub struct PreviewFrame { pub step: u32, pub width: u16, pub height: u16, pub rgb8: ByteBuf }
pub struct TaskStats { pub seconds: f32, pub peak_vram_mb: u32, pub loaded_models: Vec<Hash32> }
~~~

`WorkerKind` (`Python | Native | Wsl2 | ComfyCompat`) is part of `Hello` and of the manifest; only `Python`
is implemented (R§4). A `Wsl2` worker would speak the same frames over the stdio of `wsl.exe`; a native
worker speaks them from Rust or C++. Nothing in the protocol is Python-specific except `impl_id` strings.

### 3.8 Control protocol (`leaxer mcp` ⇄ running app)

Same framing, separate enum, carried over a local socket (Unix domain socket in a per-user runtime
directory with mode 0700, or a Windows named pipe restricted to the current user; see 8). This is what
makes agent edits appear live in the editor.

~~~rust
pub enum ControlRequest {
    Hello { client: String, token: String },        // token from a per-user 0600 file
    ListGraphs, OpenGraph { path }, NewGraph { from_template: Option<String> },
    GetGraph { graph: GraphSel, detail: Detail },   // Detail: Compact | Full | WithLayout
    Edit { graph: GraphSel, tx: Transaction },      // origin forced to Agent { client }
    Validate { graph: GraphSel },
    SearchNodes { query: String, input_type: Option<PortType>, output_type: Option<PortType> },
    DescribeNode { ty: NodeTypeId },
    ListModels { kind: Option<ModelKind>, arch: Option<Arch>, query: Option<String> },
    Run { graph: GraphSel, overrides: Vec<Override>, wait: bool },
    JobStatus { job: JobId, wait_ms: u32 }, Cancel { job: JobId },
    Outputs { job: JobId, thumbnails: ThumbSpec },
    Recipes,                                        // published graphs with interfaces
    Approve { action: RiskyAction },                // blocks until the user decides in the app
    Subscribe { topics: Vec<Topic> },               // job progress, graph changes, recipes changed
}
~~~

### 3.9 Output manifest

~~~json
{
  "format": "leaxer.manifest/1",
  "job": "01JF…", "created": "2026-…Z", "leaxer": "0.1.0",
  "graph": { …resolved graph: constants folded, seeds resolved, layout stripped… },
  "graph_hash": "blake3:…",
  "seeds": { "sampler.seed": 1240 },
  "batch_index": 2,
  "models": [ { "sha256": "…", "name": "sdxl-vpred.safetensors", "kind": "checkpoint", "arch": "sdxl",
               "attrs": { "prediction": "v_ztsnr" } } ],
  "plugins": { "core": "1.0.0" },
  "worker_env": { "id": "e3f1a9c2", "python": "3.13.x", "torch": "…", "cuda": "…", "lock_hash": "…" },
  "node_stats": { "sampler": { "seconds": 6.4, "cached": false } }
}
~~~

PNG outputs embed two compressed iTXt chunks, `leaxer.manifest` and `leaxer.graph` (the editable graph
with layout). Dropping such a PNG onto the window opens the graph in a new tab with a banner "Restored
from output — seeds fixed to the values that produced it".

---

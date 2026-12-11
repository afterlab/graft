<!-- proposal-contracts, part 2 of 5; continued from part-1.md -->

## 5. Contract C3 — core public API

### 5.1 Sessions

```rust
pub struct Session {               // one open document
    doc: Arc<GraphDoc>,            // immutable snapshot; edits produce a new Arc (imbl structural sharing)
    revision: Revision,            // u64, +1 per applied transaction (undo/redo included)
    history: History,
    selection: Selection,
    registry: Arc<NodeRegistry>,
    path: Option<PathBuf>, dirty: bool,
}
impl Session {
    pub fn new(doc: GraphDoc, registry: Arc<NodeRegistry>) -> (Session, LoadReport); // migrations, diagnostics
    pub fn snapshot(&self) -> Arc<GraphDoc>;
    pub fn revision(&self) -> Revision;
    pub fn apply(&mut self, tx: Transaction, origin: Origin, base: Option<Revision>)
        -> Result<Applied, EditError>;
    pub fn undo(&mut self, origin: Origin) -> Option<Applied>;
    pub fn redo(&mut self, origin: Origin) -> Option<Applied>;
    pub fn end_coalescing(&mut self);                  // UI calls at pointer-up / focus-out
    pub fn selection(&self) -> &Selection;
    pub fn select(&mut self, op: SelectOp) -> SelectionChanged;
    pub fn validate(&self) -> Diagnostics;             // full-document validation
    pub fn port_types(&self, scope: &Scope, node: &NodeId) -> ResolvedPorts; // bound types for drawing
    pub fn can_connect(&self, scope: &Scope, from: &OutPortRef, to: &InPortRef) -> Result<(), Mismatch>;
}
pub enum Origin { Ui, Mcp { client: String }, Cli, Undo, Redo, System }
```

### 5.2 Edit operations

```rust
pub struct Transaction { pub ops: Vec<EditOp>, pub label: Option<String>, pub coalesce: Option<CoalesceKey> }

#[serde(tag = "op", rename_all = "snake_case")]
pub enum EditOp {
    AddNode { scope: Scope, id: Option<NodeId>, ty: NodeTypeRef,
              inputs: BTreeMap<PortName, Input>, pos: Option<[f32; 2]>, title: Option<String>,
              props: BTreeMap<String, serde_json::Value> },
    RemoveNodes { scope: Scope, ids: Vec<NodeId>, reconnect: bool },  // reconnect = splice through like bypass
    Connect { scope: Scope, from: OutPortRef, to: InPortRef },        // replaces an existing link on the target
    Disconnect { scope: Scope, to: InPortRef },                       // input falls back to its constant/default
    SetInput { scope: Scope, to: InPortRef, value: serde_json::Value },
    ResetInput { scope: Scope, to: InPortRef },
    SetNodeMode { scope: Scope, ids: Vec<NodeId>, mode: NodeMode },
    SetNodeTitle { scope: Scope, id: NodeId, title: Option<String> },
    SetNodeProps { scope: Scope, id: NodeId, props: BTreeMap<String, serde_json::Value> },
    ChangeNodeVersion { scope: Scope, id: NodeId, to: NodeTypeRef },  // upgrade with migration
    AddVariadicPort { scope: Scope, id: NodeId, port: PortName },     // "values" -> adds "values.N"
    RemoveVariadicPort { scope: Scope, to: InPortRef },
    MoveNodes { scope: Scope, ids: Vec<NodeId>, delta: [f32; 2] },
    SetNodeLayout { scope: Scope, id: NodeId, layout: NodeLayout },
    AddReroute { scope: Scope, id: Option<RerouteId>, pos: [f32; 2] },
    MoveReroutes { scope: Scope, ids: Vec<RerouteId>, delta: [f32; 2] },
    RemoveReroutes { scope: Scope, ids: Vec<RerouteId> },
    SetRoute { scope: Scope, to: InPortRef, via: Vec<RerouteId> },
    AddFrame { scope: Scope, id: Option<FrameId>, frame: Frame },
    UpdateFrame { scope: Scope, id: FrameId, frame: Frame },
    RemoveFrames { scope: Scope, ids: Vec<FrameId> },
    CollapseToSubgraph { scope: Scope, ids: Vec<NodeId>, subgraph: Option<SubgraphId>, title: String },
    ExpandSubgraphCall { scope: Scope, id: NodeId },
    SetSubgraphInterface { id: SubgraphId, inputs: Vec<InterfacePort>, outputs: Vec<SubgraphOutput> },
    RemoveSubgraph { id: SubgraphId },
    ExposeInput { input: InterfaceInput },
    UnexposeInput { name: PortName },
    ExposeOutput { output: InterfaceOutput },
    UnexposeOutput { name: PortName },
    SetMeta { meta: GraphMeta },
    SetViewport { scope: Scope, viewport: Viewport },                 // never recorded in history
    Paste { scope: Scope, fragment: Fragment, at: [f32; 2] },         // ids remapped; returned in id_map
}

pub struct Applied {
    pub revision: Revision,
    pub inverse: Transaction,
    pub id_map: BTreeMap<String, String>,   // requested/fragment id -> actual id (AddNode/Paste/AddFrame…)
    pub created: Vec<(Scope, NodeId)>,
    pub diagnostics: Vec<Diagnostic>,       // warnings produced by the edit (e.g. now-missing input)
}

pub enum EditError {
    UnknownScope { scope: Scope }, UnknownNode { scope: Scope, id: NodeId },
    UnknownNodeType { ty: NodeTypeRef }, UnknownPort { node: NodeId, port: PortName },
    TypeMismatch { from: OutPortRef, to: InPortRef, found: Type, expected: TypeExpr, reason: Mismatch },
    Cycle { path: Vec<NodeId> }, DuplicateId { id: String },
    InvalidValue { to: InPortRef, reason: String }, ConstOnly { to: InPortRef }, LinkOnly { to: InPortRef },
    StaleRevision { expected: Revision, actual: Revision },
    InvalidOp { index: usize, reason: String },
}
```

Semantics:

- A transaction is all-or-nothing: ops apply in order to a working copy; any error returns
  `EditError` (with the op index inside `InvalidOp` when applicable) and the document is unchanged.
- An op may reference ids created by an earlier op of the same transaction (caller-chosen ids, or the
  fragment ids of a `Paste`), so an agent can add and wire a chain in one call.
- `base` revision: when given and not equal to the current revision → `StaleRevision` (optimistic
  concurrency for MCP; the UI passes `None`).
- Every op computes its inverse while applying; the inverse transaction is stored in history.
- **Coalescing**: consecutive transactions with the same `coalesce` key (e.g. `("set", node, port)` while
  a slider is dragged) merge into one history entry until `end_coalescing()` or a different key arrives.
- Selection is session state, not document state; selection changes are not in history. `RemoveNodes`
  prunes selection.
- `SetViewport` is not recorded in history, and a drag in progress sends nothing: the UI keeps transient
  drag offsets and commits one `MoveNodes` on release.

### 5.3 Undo/redo

`History` = two stacks of `(Transaction applied, Transaction inverse, label, origin)`, bounded (default
500 entries). Undo applies the inverse as a new revision with origin `Undo`; redo re-applies. Any new
edit clears the redo stack. Undo is per document and covers edits from every origin (an agent's edit
is undoable in the editor; the toast and history tooltip show the origin).

### 5.4 Selection

```rust
pub enum Item { Node(Scope, NodeId), Reroute(Scope, RerouteId), Frame(Scope, FrameId), Link(Scope, InPortRef) }
pub enum SelectOp { Set(Vec<Item>), Add(Vec<Item>), Remove(Vec<Item>), Toggle(Vec<Item>), Clear, All(Scope) }
pub struct Selection { items: BTreeSet<Item>, primary: Option<Item> }
```

### 5.5 Validation and diagnostics

```rust
pub struct Diagnostic {
    pub severity: Severity,            // Error | Warning | Info
    pub code: DiagCode,                // "type.mismatch", "type.arch", "input.required", "input.range",
                                       // "model.missing", "node.unknown", "node.deprecated", "graph.cycle",
                                       // "flow.interface", "list.length", "migration.applied", ...
    pub message: String,
    pub scope: Scope, pub node: Option<NodeId>, pub port: Option<PortName>,
    pub hint: Option<String>,
}
pub struct Diagnostics(pub Vec<Diagnostic>);
```

Validation checks: node types resolvable; required inputs present; constants parse to the port type
and satisfy constraints (min/max/choices); links type-check with arch binding; no cycles (subgraph
calls included, recursion forbidden); flow node bodies match their interfaces; interface binds point at
existing const-capable ports; model references resolvable (warning when missing).

### 5.6 Compile

```rust
pub struct CompileOptions<'a> {
    pub targets: Targets,                                // AllOutputs | Nodes(Vec<NodePath>) | Interface
    pub inputs: BTreeMap<PortName, serde_json::Value>,   // interface overrides
    pub seeds: &'a dyn SeedState,                        // persisted increment state per (graph id, node path)
    pub run_index: u32,                                  // for "run N times"
    pub models: &'a dyn ModelResolver,                   // ModelRef -> hash/path/arch
}
pub fn compile(doc: &GraphDoc, reg: &NodeRegistry, opts: &CompileOptions) -> Result<Plan, Diagnostics>;

pub struct Plan {
    pub graph_id: GraphId,
    pub nodes: Vec<PlanNode>,              // topologically ordered, index = PlanNodeIdx
    pub regions: Vec<Region>,              // flow constructs with sub-plans
    pub outputs: Vec<PlanOutput>,          // sink/target outputs
    pub resolved: GraphDoc,                // the user graph with seeds fixed + overrides applied (for manifests)
    pub seeds: BTreeMap<NodePath, u64>,
    pub diagnostics: Diagnostics,          // warnings only
}
pub struct PlanNode {
    pub path: NodePath,                    // "n_samp" or "n_call/n_inner" for inlined subgraphs
    pub spec: Arc<NodeSpec>,
    pub inputs: BTreeMap<PortName, PlanInput>,
    pub types: ResolvedPorts,
    pub key: Option<CacheKey>,             // None for side-effect nodes
    pub exec: ExecTarget,                  // Rust | Worker { env: EnvId, kind: WorkerKind, entry } | Region(RegionIdx)
    pub resources: ResolvedResources,      // device, model refs + sizes, vram hint
    pub effect: Option<IdempotencyKey>,
}
pub enum PlanInput { Const(ConstValue), Link { node: PlanNodeIdx, port: PortName }, Lazy(Box<PlanInput>) }
pub struct Region { pub kind: RegionKind, pub body: Plan, pub bindings: RegionBindings }
pub enum RegionKind { Map { over: Vec<PortName> }, Loop, If, Retry { on_exhausted: Exhausted } }
```

Compile steps (each its own module in `leaxer-compile`):

1. **Resolve**: node specs from the registry; apply interface overrides to bound ports.
2. **Inline** subgraph calls (`@sub/…` and subgraph-implemented plugin nodes) with scoped paths.
3. **Modes**: drop muted nodes; rewrite bypassed nodes to pass-throughs.
4. **Type check** with arch binding; insert coercions (Int→Float, Seed→Int).
5. **Lift implicit maps**: a node with `ImplicitMap` coercions becomes a one-node `Map` region; adjacent
   mapped nodes over the same list fuse into one region so a chain runs per element.
6. **Seeds**: `Fixed` → value; `Increment` → `SeedState::next(graph, path)` (+ `run_index`); `Random` →
   OS RNG in [0, 2^53); results recorded in `plan.seeds` and written into `resolved` as `Fixed`.
7. **Constant folding**: pure Rust nodes (`pure: true` in spec) whose inputs are all constants are
   evaluated now; links to them become constants. Folding sees resolved seeds, so wildcards fold per run.
8. **Prune** to nodes reachable backwards from targets (default: all `output_node` nodes); lazy inputs of
   `Switch`/`If` with constant selectors prune the unselected side.
9. **Cache keys** (§5.8), topologically.
10. **Placement**: `ExecTarget::Rust` for std nodes; workers by implementation (§11.2).

### 5.7 Seeds

`SeedState { fn next(&self, graph: GraphId, path: &NodePath, start: u64) -> u64; fn commit(&self, …) }`,
persisted in the app data dir (`seed-state.json`). The CLI uses the same store unless `--seed-state none`.

### 5.8 Cache keys

```
key = blake3( "leaxer.ck.1"
            ‖ node type id ‖ "@" ‖ node version ‖ plugin version
            ‖ for each input port in name order:
                  port name ‖ ( 0x00 ‖ canonical(const)              -- constant
                              | 0x01 ‖ upstream key ‖ upstream port ) -- link
            ‖ for each ModelFile constant: its sha256 )
```

`canonical()` = msgpack with map keys sorted, integers minimal-width, floats as f64, strings UTF-8
NFC. Map elements: `blake3(region key ‖ element index ‖ element key)`. Side-effect nodes and nodes with
`cache: none` have no key. The key never includes layout, titles or node ids, so moving or renaming
nodes keeps the cache warm.

### 5.9 The engine facade (`leaxer-core`)

```rust
#[async_trait]
pub trait EngineApi: Send + Sync {
    async fn search_nodes(&self, q: NodeQuery) -> Result<Vec<NodeSummary>>;
    async fn describe_node(&self, ty: NodeTypeRef) -> Result<NodeSpec>;
    async fn list_documents(&self) -> Result<Vec<DocInfo>>;
    async fn open_document(&self, src: DocSource) -> Result<DocId>;   // Path | New{title} | Json(GraphDoc) | Png(path)
    async fn save_document(&self, doc: DocId, path: Option<PathBuf>) -> Result<PathBuf>;
    async fn get_graph(&self, doc: DocId) -> Result<(Revision, GraphDoc)>;
    async fn edit_graph(&self, doc: DocId, tx: Transaction, base: Option<Revision>, origin: Origin) -> Result<Applied>;
    async fn undo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>>;
    async fn redo(&self, doc: DocId, origin: Origin) -> Result<Option<Revision>>;
    async fn validate(&self, src: GraphSource) -> Result<Diagnostics>;
    async fn run(&self, req: RunRequest) -> Result<JobId>;
    async fn cancel(&self, job: JobId) -> Result<()>;
    async fn job_status(&self, job: JobId) -> Result<JobSnapshot>;
    async fn outputs(&self, job: JobId) -> Result<Vec<OutputRecord>>;
    async fn list_models(&self, q: ModelQuery) -> Result<Vec<ModelEntry>>;
    async fn list_recipes(&self) -> Result<Vec<RecipeInfo>>;
    async fn request_approval(&self, req: ApprovalRequest) -> Result<ApprovalDecision>;
    fn subscribe(&self) -> EventStream;                               // async stream of EngineEvent
}

pub struct RunRequest {
    pub source: GraphSource,                       // Doc(DocId) | Graph(GraphDoc) | Recipe { slug }
    pub inputs: BTreeMap<PortName, serde_json::Value>,
    pub targets: Targets,
    pub count: u32,                                // queue N runs (seeds advance per run_index)
    pub priority: Priority,
    pub approve_effects: bool,                     // side-effect nodes run only when true (and approved)
    pub cache: CacheMode,                          // Use | Refresh | Off
    pub origin: Origin,
}

pub enum EngineEvent {
    DocChanged { doc: DocId, revision: Revision, origin: Origin },
    SelectionChanged { doc: DocId },
    JobQueued { job: JobId, origin: Origin }, JobStarted { job: JobId },
    NodeState { job: JobId, node: NodePath, state: NodeRunState },   // Queued|Cached|Running|Done|Failed|Skipped
    NodeProgress { job: JobId, node: NodePath, step: u32, total: u32, activity: Activity, message: Option<String> },
    NodePreview { job: JobId, node: NodePath, step: u32, image: PreviewImage },   // RGBA8, ≤ 512 px side
    JobFinished { job: JobId, status: JobStatus, outputs: Vec<OutputRecord>, error: Option<ErrorInfo> },
    WorkerState { env: EnvId, state: WorkerLifecycle },
    ModelsChanged, RecipesChanged,
    ApprovalRequested { req: ApprovalRequest }, ApprovalResolved { id: ApprovalId, decision: ApprovalDecision },
    Log(LogRecord),
}
```

`LocalEngine` implements `EngineApi` and also exposes synchronous accessors the UI uses inside render
(`with_session(doc, |s| …)`, `registry()`, `models()`) so drawing never awaits. `IpcEngine` (in
`leaxer-ipc`) implements the same trait over the app socket. The engine owns a tokio multi-thread
runtime; events reach GPUI through an `async-channel` drained by a `cx.spawn` task that updates entities
and calls `cx.notify()` (progress/preview events coalesced to one repaint per frame).


---

## 6. Contract C4 — node specs and the plugin manifest

### 6.1 Plugin layout

```
<plugin>/
  leaxer-plugin.json        manifest (generated by the SDK from Python declarations, committed)
  pyproject.toml            package metadata + pinned dependencies
  pylock.toml | uv.lock     lockfile for the plugin's dependencies
  src/<package>/…           node code (loaded by path; the plugin itself is not pip-installed)
  subgraphs/*.leaxer.json   subgraph-implemented nodes
  configs/…                 vendored model configs/tokenizers (core pack)
```

Python plugins author nodes with SDK decorators (§8); `python -m leaxer.sdk build-manifest` writes
`leaxer-plugin.json` including `manifest_hash` (blake3 of the canonical node list). On worker start the
SDK re-derives the declarations and refuses to serve a plugin whose hash differs (stale manifest),
so the static manifest and the code cannot drift. Rust std nodes are declared by the same structs,
compiled in (`leaxer.std`, `leaxer.flow`).

### 6.2 Node spec

```rust
pub struct PluginManifest {
    pub manifest_version: u32,                 // 1
    pub name: PluginName,                      // "leaxer.core" — prefix of node type ids
    pub version: semver::Version,
    pub title: String, pub license: String,
    pub sdk: semver::VersionReq,
    pub environment: Option<EnvironmentSpec>,  // None for Rust plugins
    pub archs: Vec<ArchSpec>,
    pub opaque_types: Vec<OpaqueTypeSpec>,
    pub nodes: Vec<NodeSpec>,
    pub subgraph_nodes: Vec<SubgraphNodeSpec>, // node types implemented by a bundled subgraph
    pub manifest_hash: String,
}
pub struct EnvironmentSpec {
    pub kind: WorkerKind,                      // python (implemented) | native | wsl2 | comfy_compat
    pub python: Option<String>,                // "3.13"
    pub group: String,                         // plugins with the same group may share an environment
    pub lock: Option<String>,                  // relative path of the lockfile
    pub torch: Option<TorchSpec>,              // { index: "cu128" | "cu130" | "cpu" | "rocm…" }
    pub launch: Option<LaunchSpec>,            // native exe / WSL distro hints (product scope)
}
pub struct ArchSpec { pub id: ArchId, pub parent: Option<ArchId>, pub title: String,
                      pub latent: Option<LatentSpec> }        // { channels: 4 | 16, downscale: 8 }
pub struct OpaqueTypeSpec { pub kind: OpaqueKind, pub title: String, pub description: String }

pub struct NodeSpec {
    pub id: String,                            // "Sampler"   (full id: "<plugin>@<major>.<minor>/<id>")
    pub version: NodeVersion,                  // "1.0"
    pub title: String, pub category: String, pub description: String,
    pub inputs: Vec<PortSpec>,
    pub outputs: Vec<OutPortSpec>,
    pub type_params: Vec<TypeParam>,
    pub ports_from: Option<PortsFrom>,         // flow nodes: ports derived from props.body
    pub implementations: Vec<ImplSpec>,        // ≥1; the scheduler picks an available one
    pub resources: ResourceSpec,
    pub cache: CachePolicy,                    // memory | disk | none
    pub pure: bool,                            // Rust only: may be constant-folded
    pub effect: Option<EffectSpec>,            // side-effect node (§9.4)
    pub output_node: bool,                     // a default target (save, preview)
    pub deprecated: Option<String>,
    pub migrations: Vec<Migration>,            // from older majors (§6.5)
    pub comfy: Option<ComfyAlias>,             // ComfyUI import mapping (product scope, declared now)
}
pub struct PortSpec {
    pub name: PortName, pub ty: TypeExpr,
    pub label: Option<String>, pub description: Option<String>,
    pub default: Option<serde_json::Value>,
    pub optional: bool,
    pub variadic: Option<Variadic>,            // { min, max } → ports "name.0", "name.1", …
    pub lazy: bool,                            // evaluated only if the implementation asks (Switch/If)
    pub link_only: bool, pub const_only: bool,
    pub advanced: bool,                        // collapsed under "Advanced" in node and inspector
    pub constraints: Constraints,              // min, max, step, choices, regex, multiline, file exts
    pub widget: Option<WidgetHint>,
}
pub struct OutPortSpec { pub name: PortName, pub ty: TypeExpr, pub label: Option<String> }
pub struct TypeParam { pub name: VarName, pub kind: TypeParamKind, pub bind: Option<BindRule> }
pub enum TypeParamKind { Arch { bound: Option<ArchId> }, Type }
pub enum BindRule { FromInput(PortName), FromModelFile(PortName) }   // e.g. A := detected arch of "ckpt"

pub enum WidgetHint {                      // the closed set of app-provided widgets (R§4)
    Slider { log: bool }, Number, Text, Prompt, Select, Toggle, Seed, Color { alpha: bool },
    Image, MaskPainter { image_port: Option<PortName> }, Curve { channels: CurveChannels },
    File { extensions: Vec<String> }, Model { kind: ModelKind, arch: Option<ArchId> },
}

pub struct ImplSpec {
    pub worker: WorkerKind,                    // rust | python | native | wsl2 | comfy_compat
    pub entry: String,                         // "leaxer_core.sampling.nodes:sampler" | Rust fn id | exe op
    pub priority: i32,                         // preferred implementation first
    pub platforms: Vec<Platform>,              // empty = all
}
pub struct ResourceSpec {
    pub device: Device,                        // gpu | cpu | any
    pub models: Vec<PortName>,                 // inputs carrying Model/Clip/Vae/ModelFile values
    pub vram_hint_mb: Option<u32>,             // static extra beyond model weights (activations)
    pub chain: bool,                           // GPU chain member: co-locate with producers (§11.2)
}
pub struct EffectSpec { pub kind: String, pub requires_approval: bool }
pub struct ComfyAlias { pub class_type: String, pub inputs: BTreeMap<String, PortName>,
                        pub outputs: Vec<PortName>, pub widgets: Vec<PortName> } // widgets_values order
pub enum WorkerKind { Rust, Python, Native, Wsl2, ComfyCompat, Unknown(String) }
```

### 6.3 Archs registered by the core pack

| id | parent | latent | notes |
|---|---|---|---|
| `sdxl` | — | 4 ch, /8 | Illustrious/NoobAI/Pony-style checkpoints are `sdxl`; prediction type lives in the model descriptor, not the arch |
| `flux1` | — | 16 ch, /8 | encoders/conditioning are family-level `flux1` |
| `flux1.dev` | `flux1` | inherits | guidance-distilled (guidance embedder present) |
| `flux1.schnell` | `flux1` | inherits | timestep-distilled, no shift, no guidance |
| `flux1.fill`, `flux1.depth`, `flux1.canny`, `flux1.kontext` | `flux1` | inherits | registered for product scope; no prototype loader accepts them yet |

Because the sampler is declared `Model<A>, Conditioning<A>, Latent<A>`, one Sampler node serves every
family and a FLUX latent can never be fed to an SDXL model (R§5, mixed graphs go through `Image`).

### 6.4 Example node (JSON as it appears in the manifest)

```json
{ "id": "Sampler", "version": "1.0", "title": "Sampler", "category": "sampling",
  "type_params": [ { "name": "A", "kind": { "arch": {} } } ],
  "inputs": [
    { "name": "model", "ty": "Model<A>" },
    { "name": "positive", "ty": "Conditioning<A>" },
    { "name": "negative", "ty": "Conditioning<A>", "optional": true },
    { "name": "latent", "ty": "Latent<A>" },
    { "name": "seed", "ty": "Seed", "default": { "mode": "random", "value": 0 }, "widget": { "seed": {} } },
    { "name": "steps", "ty": "Int", "default": 28, "constraints": { "min": 1, "max": 200 }, "widget": { "slider": { "log": false } } },
    { "name": "cfg", "ty": "Float", "default": 6.0, "constraints": { "min": 0, "max": 30, "step": 0.1 } },
    { "name": "sampler", "ty": "String", "default": "euler",
      "constraints": { "choices": ["euler","euler_ancestral","dpmpp_2m","dpmpp_2m_sde","dpmpp_sde","dpmpp_3m_sde","ddim","uni_pc"] },
      "widget": { "select": {} } },
    { "name": "scheduler", "ty": "String", "default": "normal",
      "constraints": { "choices": ["normal","karras","exponential","sgm_uniform","simple","beta"] } },
    { "name": "denoise", "ty": "Float", "default": 1.0, "constraints": { "min": 0, "max": 1, "step": 0.01 } },
    { "name": "cfg_rescale", "ty": "Float", "default": 0.0, "advanced": true, "constraints": { "min": 0, "max": 1 } }
  ],
  "outputs": [ { "name": "latent", "ty": "Latent<A>" } ],
  "implementations": [ { "worker": "python", "entry": "leaxer_core.sampling.nodes:sampler", "priority": 0 } ],
  "resources": { "device": "gpu", "models": ["model"], "chain": true },
  "cache": "disk", "output_node": false,
  "comfy": { "class_type": "KSampler", "inputs": { "latent_image": "latent", "sampler_name": "sampler" },
             "outputs": ["latent"], "widgets": ["seed", "~control_after_generate", "steps", "cfg", "sampler", "scheduler", "denoise"] } }
```

### 6.5 Versioning and migrations

- Minor version bumps may only add optional inputs/outputs or widen types; no migration needed.
- A new major declares `migrations: [{ "from": "1", "ops": [...] }]` with declarative ops:
  `rename_input`, `rename_output`, `remove_input`, `add_input { value }`, `map_value { input, map }`,
  `retype { to: "<plugin>@2.0/NewName" }`. Migrations run in Rust on load (no Python), produce an Info
  diagnostic, and mark the document dirty.
- The plugin version (semver) participates in cache keys; the node version identifies the contract.

### 6.6 Subgraph-implemented nodes

`subgraph_nodes: [{ "id": "FaceDetailer", "version": "1.0", "file": "subgraphs/face_detailer.leaxer.json" }]`.
The file is an ordinary graph whose `interface` becomes the node's ports. The compiler inlines it, so
composite convenience nodes cost no Python and stay inspectable ("Expand" in the UI copies the body
into the document).


---

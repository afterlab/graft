# Leaxer prototype — design proposal: contracts first

Status: proposal. Binding input: [REQUIREMENTS.md](../../REQUIREMENTS.md). Section numbers like "R§7" refer to it.

This proposal fixes every interface that more than one lane touches — the graph document, the type
system, the core edit/compile/run API, the worker protocol, the plugin manifest, the Python SDK, the
app IPC, MCP tools and the CLI — precisely enough that five lanes can build against them at the same
time, and so that the product scope in R§3 (more FLUX variants, large video+audio models, TTS, lip sync,
native/WSL2/comfy-compat workers, recipes, ComfyUI import) fits in without changing a contract.

Legend for factual claims about third-party code: **[src]** = read in the actual source of the pinned
version during this design; **[mem]** = from memory, not re-checked; the full list is in §17.

Contents

1. Principles and invariants
2. Repository, crates and packages
3. Contract C1 — type system
4. Contract C2 — graph document format
5. Contract C3 — core public API (sessions, edit ops, undo, selection, validation, compile, run, events)
6. Contract C4 — node specs and the plugin manifest
7. Contract C5 — worker protocol
8. Contract C6 — Python SDK surface
9. Contract C7 — outputs, manifests, caches
10. Contract C8 — app IPC, MCP tools, CLI
11. Execution and scheduling
12. Model registry and Python environments
13. Python worker internals and the core node pack (every R§7 node)
14. UI architecture (every R§8 item)
15. Windows considerations
16. Product-scope accommodation matrix (R§3)
17. Verified and unverified claims
18. Build plan: lanes and work packages
19. Risks

---

## 1. Principles and invariants

1. **One document, one edit path.** The core crate owns the graph document. The UI, MCP and CLI change a
   graph only by submitting typed edit transactions to a core session; every transaction is atomic,
   validated, invertible (undo) and broadcast as an event. The UI keeps no shadow model of the graph.
2. **Static declarations.** Every node — Rust primitive, Python, subgraph-implemented, or (in product
   scope) native/WSL2/comfy-compat — is declared in a manifest the app reads without starting Python.
   Listing, searching, type checking, compiling and drawing need no worker.
3. **Values stay where they are produced.** Tensors and loaded models live in the worker that made them;
   the host holds handles. Bytes move only for previews, saved outputs, disk cache, or the rare
   cross-environment edge, and then through shared memory (or chunked frames / files where shared
   memory is unavailable, e.g. WSL2).
4. **Models are descriptors.** A `Model<arch>` value is a serialisable recipe (base file hash + patch stack + sampling
   settings). Any worker of the right environment can rematerialise it; the worker's model manager
   caches the live object. This makes model values cacheable, survivable across worker restarts and
   cheap to pass around.
5. **Determinism is the core's job.** Seeds are resolved by the core and recorded; noise is drawn on the
   CPU from an explicit generator; cache keys are Merkle hashes over canonical encodings.
6. **Contracts are versioned data.** Graph format, manifest, worker protocol and IPC each carry a version;
   unknown fields are preserved (documents) or ignored (messages); enums have an `unknown` fallback.
7. **No pickle across any boundary.** The worker protocol is msgpack; opaque plugin types serialise
   through registered tensor bundles. Loading pickle-based model files (some `.pt`/`.pth`) is an
   explicit, approved action (§10.4).
8. **No raw design values outside the token crate**: colours, pixel/rem sizes and durations come from
   `leaxer-tokens`; a grep check in `xtask` enforces it (§14.1).
9. Files stay under ~700 lines; module boundaries below are drawn so that holds.


---

## 2. Repository, crates and packages

```
leaxer/
  Cargo.toml                    workspace (edition 2024), [workspace.dependencies] pins every shared crate
  crates/
    leaxer-types/               C1 + C4 data types: Type, TypeExpr, ArchRegistry, NodeSpec, PortSpec,
                                WidgetHint, ConstValue, ModelRef, ids. serde + schemars only.
    leaxer-protocol/            C5 message types, framing codec (sync + tokio), schema emitter.
    leaxer-graph/               C2 + C3 document: GraphDoc, Session, EditOp/Transaction, apply/inverse,
                                History, Selection, validation, migrations, fragments.
    leaxer-compile/             C3 compile: inline, bypass, implicit map, type check, seeds, folding,
                                pruning, cache keys, regions → Plan.
    leaxer-std/                 Rust primitive + flow node specs and implementations (RustNode trait).
    leaxer-registry/            plugin discovery + manifest loading (NodeRegistry), model registry
                                (scan, header parsing, detection, hashing).
    leaxer-runtime/             env manager (uv), worker supervisor, shared memory, scheduler/executor,
                                job queue, caches, outputs + manifests, approvals queue.
    leaxer-core/                facade: Engine (LocalEngine), EngineApi trait, DocumentStore, events,
                                config loading. The only crate UI/MCP/CLI depend on for engine work.
    leaxer-ipc/                 C8 app IPC: local socket / named pipe server + IpcEngine client.
    leaxer-mcp/                 rmcp server generic over EngineApi; recipe tools.
    leaxer-tokens/              design tokens (single source of colours, sizes, type, motion, sockets).
    leaxer-ui/                  GPUI app on gpui-kit: shell, dock, canvas, panels, app mode.
    leaxer-app/                 the one binary `leaxer`: GUI by default, subcommands for CLI and MCP.
  python/
    leaxer-sdk/                 pure-Python SDK + worker runtime (package `leaxer`)
    plugins/leaxer-core/        built-in node pack (ordinary plugin; package `leaxer_core`)
    plugins/leaxer-detect/      detection/segmentation nodes (ultralytics + SAM), separate plugin (§13.9)
  protocol/
    worker.schema.json          generated from leaxer-protocol (committed)
    ipc.schema.json             generated from leaxer-core::api (committed)
    plugin-manifest.schema.json generated from leaxer-types::spec (committed)
    graph.schema.json           generated from leaxer-graph (committed)
  assets/fonts/                 Inter, Geist Mono (OFL, licence files alongside)
  examples/                     example graphs with placeholder model names
  xtask/                        codegen (schemas, Python protocol module), token grep check
```

Crate dependency direction (no cycles):

```
leaxer-types ─┬─> leaxer-protocol
              ├─> leaxer-graph ──> leaxer-compile ──┐
              ├─> leaxer-std ───────────────────────┤
              └─> leaxer-registry ──────────────────┼─> leaxer-runtime ─> leaxer-core ─┬─> leaxer-ipc
                                                    │                                  ├─> leaxer-mcp
leaxer-tokens ──────────────────────────────────────┴────────────────> leaxer-ui <─────┘
leaxer-app = leaxer-ui + leaxer-core + leaxer-ipc + leaxer-mcp
```

Key third-party crates (pinned in the workspace): `gpui-kit = "0.13"` (default features; the app never
lists GPUI itself, imports come from `gpui_kit::*`), `image = "0.25"` (only to build GPUI `RenderImage`
frames; same major as GPUI's), `rmcp = "3.13"` (features `server`, `macros`, `transport-io`),
`rmp-serde`, `serde_bytes`, `serde_json`, `schemars`, `tokio`, `async-channel`, `interprocess` (local
sockets / named pipes), `memmap2`, `rustix` (POSIX shm), `windows-sys` (file mappings, job objects,
console), `blake3` (cache keys), `sha2` (model hashes), `safetensors` (header types only), `png`
(manifest chunk read), `imbl` (persistent maps for cheap document snapshots), `keyring`, `notify`,
`directories`, `clap`, `tracing`, `rand_chacha` (seeded wildcard choices), `open` (system default app).

Python side: Python 3.13 (uv-managed), `torch` (CUDA wheels from the PyTorch index), `diffusers==0.43.*`,
`transformers==5.*`, `safetensors`, `gguf`, `bitsandbytes` (NF4 option), `spandrel==0.4.*`, `torchsde`
(Brownian-tree noise), `scipy` (beta schedule), `pillow`, `numpy`, `msgpack`; the detect plugin adds
`ultralytics` and `segment-anything`. No ComfyUI code is copied (it is GPL-3.0); samplers follow
k-diffusion (MIT) and the original papers.

---

## 3. Contract C1 — type system (`leaxer-types`)

### 3.1 Types

```rust
/// Dotted architecture path. A child accepts where its ancestor is required:
/// "flux1.dev" is assignable to "flux1". Registered by plugins (§6.3).
pub struct ArchId(SmolStr);          // "sdxl", "flux1", "flux1.dev", "flux1.schnell", "flux1.fill", ...
pub struct OpaqueKind(SmolStr);      // "<plugin>.<kind>", e.g. "leaxer.core.detections"
pub struct Mime(SmolStr);            // "image/png", "image/*", "text/vtt", "*/*"
pub struct ModelKind(SmolStr);       // "checkpoint" | "diffusion_model" | "vae" | "lora" | "text_encoder"
                                     // | "upscale" | "detector.bbox" | "detector.segm" | "sam" | "lut" | ...

pub enum Type {
    Int, Float, String, Bool, Seed,
    Image,                 // batch tensor [B,H,W,C] float 0..1 (C = 3 or 4)
    Mask,                  // batch tensor [B,H,W] float 0..1
    Audio,                 // [B?,C,T] + sample_rate (declared; product scope)
    Video,                 // frames handle + fps + optional audio (declared; product scope)
    Model(ArchId), Clip(ArchId), Vae(ArchId), Conditioning(ArchId), Latent(ArchId),
    List(Box<Type>),
    Opaque(OpaqueKind),
    File(Mime),
    ModelFile(ModelKind),  // a hash-addressed reference to a model file (addition to R§5, see 3.4)
}

/// What node specs declare: types that may contain variables.
pub enum TypeExpr {
    Concrete(Type),
    /// Arch-parameterised constructor with an arch variable, optional upper bound:
    /// "Latent<A>", "Model<A: flux1>"
    ArchVar { ctor: ArchCtor, var: VarName, bound: Option<ArchId> },
    /// Whole-type variable: "T", "List<T>"
    Var(VarName),
    List(Box<TypeExpr>),
}
pub enum ArchCtor { Model, Clip, Vae, Conditioning, Latent }
```

**Text form** (used in manifests, documents, MCP and the UI; `Display`/`FromStr` round-trip, serde
serialises types as these strings): `Int`, `Latent<sdxl>`, `Model<A: flux1>`, `List<Image>`,
`Opaque<leaxer.core.detections>`, `File<image/*>`, `ModelFile<lora>`, `T`.

### 3.2 Assignability and unification

`assignable(src: &Type, dst: &TypeExpr, env: &mut Bindings) -> Result<Coercion, Mismatch>`:

| src → dst | result |
|---|---|
| equal | `Coercion::None` |
| `X<a>` → `X<b>` (same ctor) | ok iff `a` equals or descends from `b`; else `Mismatch::Arch` |
| `X<a>` → `X<V: bound>` | ok iff `a` descends from `bound` and is on one ancestor chain with the current binding of `V`; `V` binds to the more specific of the two |
| `Int` → `Float` | `Coercion::IntToFloat` |
| `Seed` → `Int` | `Coercion::SeedToInt` (resolved seed) |
| `File<image/png>` → `File<image/*>` | ok (mime pattern match) |
| `List<T>` → `U` where `T` → `U` | `Coercion::ImplicitMap` — the node is mapped over the list (§5.6) |
| `T` → `Var` | binds `Var` := `T`, or checks the existing binding |
| anything else | `Mismatch` with a human-readable reason |

Bindings are per node instance. Output types substitute the bindings; an unbound arch variable on an
output is an error unless the spec binds it from a constant (`from_input`) or from a model file's
detected architecture (`from_model_file`) — see `TypeParam` in §6.2. "Wrong-architecture links are
rejected while editing" = `Connect` runs this check against the node's current bindings and refuses
with `EditError::TypeMismatch { reason: Arch { expected, found } }`.

### 3.3 Lists versus batches

`Image`, `Mask`, `Latent` carry a batch dimension inside one value; `List<T>` is a sequence of separate
values (different sizes allowed). Conversions are explicit nodes (`BatchToList`, `ListToBatch`). A node
fed `List<T>` where it declares `T` is implicitly mapped; several list inputs zip (equal lengths, or
length 1 broadcasts); mismatched lengths are a runtime error naming both ports.

### 3.4 Why `ModelFile<kind>`

R§5 lists the parametric types; model files additionally need a hash-addressed reference type so that
loaders, the model picker widget, recipes' download lists and manifests all speak the same value:

```rust
pub struct ModelRef {
    pub sha256: Option<Sha256>,      // canonical identity (interoperable with Hugging Face / community hashes)
    pub name: String,                // friendly name, e.g. "sdxl-vpred.safetensors"
    pub kind: ModelKind,
    pub arch: Option<ArchId>,        // as detected by the registry (cached in the document for offline typing)
    pub size: Option<u64>,
    pub sources: Vec<ModelSource>,   // optional download sources (recipes)
}
pub enum ModelSource { HuggingFace { repo: String, file: String, revision: Option<String> }, Url { url: String } }
```

Resolution: by `sha256` in the registry; if the hash is absent (not yet hashed), by `name`, then hash
and pin. A graph whose model is missing still loads, types (from the cached `arch`) and validates with a
`model.missing` diagnostic.

### 3.5 Constant values

```rust
pub enum ConstValue {
    Int(i64), Float(f64), String(String), Bool(bool),
    Seed(SeedSpec), ModelFile(ModelRef), File(FileRef),
    List(Vec<ConstValue>), Null,
}
pub struct SeedSpec { pub mode: SeedMode, pub value: u64 }   // value < 2^53 (JSON-safe)
pub enum SeedMode { Fixed, Random, Increment }
pub struct FileRef { pub path: String, pub sha256: Option<Sha256> } // relative to the graph's input dir or absolute
```

Documents store constants as plain JSON; they are interpreted against the port type at validation
(so `1` on a `Float` port is `1.0`). Canonical encoding for cache keys is defined in §5.8.


---

## 4. Contract C2 — graph document format (`leaxer-graph`)

One JSON format for editor and engine; file extension `.leaxer.json` (plain `.json` is accepted).

### 4.1 Shape

```json
{
  "format": "leaxer.graph",
  "version": 1,
  "id": "0193c6a8-4b1e-7c3a-9d2f-1f6e0c9b7a10",
  "meta": { "title": "SDXL v-pred + hires", "description": "", "tags": [],
            "recipe": { "slug": "anime_portrait", "description": "…", "publish": true } },
  "requires": { "plugins": { "leaxer.core": "^0.1", "leaxer.std": "^0.1" } },
  "nodes": {
    "n_ckpt": { "type": "leaxer.core@1.0/LoadCheckpoint",
                "inputs": { "ckpt": { "value": { "sha256": "…", "name": "sdxl-vpred.safetensors",
                                                 "kind": "checkpoint", "arch": "sdxl" } },
                            "prediction": { "value": "auto" } } },
    "n_pos":  { "type": "leaxer.core@1.0/TextEncodeSDXL",
                "inputs": { "clip": { "from": "n_ckpt:clip" }, "text": { "value": "a lighthouse, (dusk:1.2)" } } },
    "n_seed": { "type": "leaxer.std@1.0/Seed", "inputs": { "seed": { "value": { "mode": "random", "value": 0 } } } },
    "n_samp": { "type": "leaxer.core@1.0/Sampler", "title": "Base pass", "mode": "active",
                "inputs": { "model": { "from": "n_ckpt:model" }, "positive": { "from": "n_pos:conditioning" },
                            "seed": { "from": "n_seed:seed" }, "steps": { "value": 28 } } }
  },
  "subgraphs": {
    "sg_detail": { "title": "Detail pass",
                   "inputs":  [ { "name": "image", "type": "Image" }, { "name": "denoise", "type": "Float", "default": 0.4 } ],
                   "outputs": [ { "name": "image", "type": "Image", "from": "n_dec:image" } ],
                   "nodes": { "n_enc": { "type": "leaxer.core@1.0/VAEEncode", "inputs": { "image": { "from": "$in:image" } } } } }
  },
  "interface": {
    "inputs":  [ { "name": "prompt", "type": "String", "bind": ["n_pos:text"], "label": "Prompt",
                   "widget": { "kind": "prompt" }, "group": "Main" } ],
    "outputs": [ { "name": "image", "type": "Image", "from": "n_save:image" } ]
  },
  "layout": {
    "root": {
      "nodes": { "n_ckpt": { "pos": [-640, 0], "width": 288 } },
      "reroutes": { "r_1": [120, 40] },
      "routes": { "n_samp:model": ["r_1"] },
      "frames": { "f_1": { "rect": [-700, -80, 900, 520], "title": "Load", "color": "label3" } },
      "viewport": { "center": [0, 0], "zoom": 1.0 }
    },
    "sg_detail": { "nodes": {} }
  }
}
```

### 4.2 Rules

- **Ids.** `NodeId` = `[a-z][a-z0-9_]{1,31}`, unique per scope; generated ids are `n_` + 6 base32
  chars; agents may choose readable ids (`n_samp`). `$in` is the reserved pseudo-node for a subgraph's
  inputs. Reroutes `r_*`, frames `f_*`, subgraphs `sg_*`.
- **Ports are named**, `[a-z][a-z0-9_]*`, plus `name.N` for variadic instances (§6.2).
- **Inputs** are either `{ "value": <json> }` (constant) or `{ "from": "<node>:<port>" }` (link). An
  input that is absent takes the spec default. Every input may be either; there is no widget/socket split.
- **Node type reference**: `<plugin>@<major>.<minor>/<Name>`, or `@sub/<subgraph id>` for a local
  subgraph call. Resolution picks the installed version with the same major and ≥ minor; an older
  major runs the declared migration chain (§6.5) on load.
- **`mode`**: `active` (default) | `bypass` (each output is fed from the first input of an assignable type;
  error if none) | `muted` (node and everything only it feeds are pruned).
- **`interface`** declares the root graph's inputs/outputs (app mode, recipes, MCP recipe tools, CLI
  `--input`). Inputs *bind* to one or more node inputs whose constants they override; the graph stays
  runnable on its own.
- **`layout`** is per scope (`root` or a subgraph id) and is ignored by validation, compile and cache
  keys. Reroutes are layout-only: a link is identified by its destination port and `routes` lists the
  reroute points it passes through (several links may share a reroute).
- Unknown top-level and per-node keys are preserved on load/save (`#[serde(flatten)] extra`).

### 4.3 Rust model

```rust
pub struct GraphDoc {
    pub format: FormatTag, pub version: u32, pub id: GraphId,
    pub meta: GraphMeta, pub requires: Requires,
    pub nodes: imbl::OrdMap<NodeId, Node>,
    pub subgraphs: imbl::OrdMap<SubgraphId, Subgraph>,
    pub interface: Interface,
    pub layout: Layout,
    pub extra: BTreeMap<String, serde_json::Value>,
}
pub struct Node {
    pub ty: NodeTypeRef,
    pub inputs: BTreeMap<PortName, Input>,
    pub title: Option<String>,
    pub mode: NodeMode,
    pub props: BTreeMap<String, serde_json::Value>,   // spec-defined non-port settings, e.g. flow bodies
    pub extra: BTreeMap<String, serde_json::Value>,
}
pub enum Input { Const { value: serde_json::Value }, Link { from: OutPortRef } }
pub struct OutPortRef { pub node: NodeId, pub port: PortName }   // text "n_x:port"
pub struct InPortRef  { pub node: NodeId, pub port: PortName }
pub enum Scope { Root, Subgraph(SubgraphId) }

pub struct Subgraph { pub title: String, pub inputs: Vec<InterfacePort>, pub outputs: Vec<SubgraphOutput>,
                      pub nodes: imbl::OrdMap<NodeId, Node> }
pub struct InterfacePort { pub name: PortName, pub ty: TypeExpr, pub default: Option<serde_json::Value>,
                           pub label: Option<String>, pub widget: Option<WidgetHint>,
                           pub constraints: Constraints, pub group: Option<String> }
pub struct SubgraphOutput { pub name: PortName, pub ty: TypeExpr, pub from: OutPortRef }
pub struct Interface { pub inputs: Vec<InterfaceInput>, pub outputs: Vec<InterfaceOutput> }
pub struct InterfaceInput { pub port: InterfacePort, pub bind: Vec<InPortRef> }
pub struct InterfaceOutput { pub name: PortName, pub from: OutPortRef, pub label: Option<String> }

pub struct Layout { pub scopes: BTreeMap<String, ScopeLayout> }   // "root" | subgraph id
pub struct ScopeLayout {
    pub nodes: BTreeMap<NodeId, NodeLayout>,
    pub reroutes: BTreeMap<RerouteId, [f32; 2]>,
    pub routes: BTreeMap<InPortRef, Vec<RerouteId>>,
    pub frames: BTreeMap<FrameId, Frame>,
    pub viewport: Option<Viewport>,
}
pub struct NodeLayout { pub pos: [f32; 2], pub width: Option<f32>, pub height: Option<f32>,
                        pub collapsed: bool, pub color: Option<TokenName> }
pub struct Frame { pub rect: [f32; 4], pub title: String, pub color: TokenName }
pub struct Viewport { pub center: [f32; 2], pub zoom: f32 }
```

Layout coordinates are *graph units*: logical pixels at zoom 1 with the default rem size.

### 4.4 Structured control flow (`leaxer.flow@1.0`, Rust)

Bodies are subgraphs referenced by `props.body` (and `props.then/else`); the node's ports are derived
from the body interface (`PortsFrom::Subgraph` in its spec), so the UI and type checker see ordinary
typed ports.

| Node | props | ports | semantics |
|---|---|---|---|
| `Map` | `body`, `over: [port]` | body inputs; `over` ports become `List<T>`; outputs `List<U>` | runs the body per element (zip/broadcast as §3.3); elements are independent tasks |
| `Loop` | `body` | `count: Int` + body inputs; body ports named `state_*` are carried (output `state_x` feeds input `state_x` of the next iteration); body outputs `collect_*` are gathered | sequential fold; outputs final `state_*` and `List<…>` of `collect_*` |
| `If` | `then`, `else` | `cond: Bool` + the (identical) interface of both bodies | only the chosen body and its exclusive upstream are evaluated |
| `Retry` | `body`, `on_exhausted: fail \| last` | `max_attempts: Int`, `seed: Seed` + body inputs; body has inputs `attempt: Int`, `seed: Seed` and output `accept: Bool` | attempt k runs with seed + k; stops at the first `accept = true`; outputs the accepted attempt's outputs plus `attempts: Int` |

Generate → QA → retry: body = sampler chain + a score node + `Compare` → `accept`. `Switch` (std) selects between values and evaluates only the
selected input (lazy ports); `If` is for whole sub-computations.


---

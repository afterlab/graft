# Contract: core public Rust API

Code: `crates/leaxer-graph` (documents, sessions, edits), `crates/leaxer-compile` (plans, cache keys),
`crates/leaxer-engine` (jobs, outputs, manifests), `crates/leaxer-core` (`EngineApi`, events, config,
approvals). Traces to R§4 (core owns document, edit ops, undo, validation, selection), R§5 (compile,
cache, seeds, manifests, side effects), R§6 (scheduler, cancel, queue), R§9 (one API for UI/CLI/MCP).

## 1. Principles

1. **One document, one write path.** The UI, MCP, CLI `--set`, paste and migrations all produce
   `EditOp`s inside a `Transaction` applied to a `Session`. The UI keeps no shadow model: it draws
   `Session::snapshot()` plus transient gesture state.
2. **The preview never disagrees with the commit.** Wire snapping, insert-on-link and drop targets ask
   `Session::can_connect`, the same function `Connect` uses.
3. **Everything is labelled.** Each transaction carries a label and an `Origin`
   (`ui | mcp{client} | cli | undo | redo | system`). Agent edits share the undo stack and show their
   origin in history and toasts.

## 2. Sessions and transactions

`Session` = immutable `Arc<GraphDoc>` snapshot (structural sharing via `imbl`), `Revision` (+1 per
applied transaction, undo/redo included), history, selection, path, dirty flag.

- **Atomic.** Ops apply in order to a working copy; any failure returns `EditError` (with the op index
  in `InvalidOp` where relevant) and the document is unchanged. Display text is one sentence that the
  status line shows and MCP returns verbatim.
- **Chaining.** An op may reference ids created by an earlier op of the same transaction (caller-chosen
  ids, or a `Paste` fragment's ids), so an agent can add and wire a chain in one call.
  `Applied.id_map` maps requested ids to actual ids; an op that asked for none is listed as `#<op index>`
  (a `collapse_to_subgraph` lists its subgraph as `#<op index>:subgraph`). The transaction stored in
  history carries every generated id, so redo recreates exactly the same ids.
- **No-ops.** A transaction that leaves the document unchanged does not bump the revision and is not
  recorded (setting a slider to the value it has is not an undo step). A transaction of only `SetViewport`
  ops bumps the revision but is not recorded and does not mark the document dirty.
- **Optimistic concurrency.** `apply(tx, origin, base)`: when `base` is given and differs from the
  current revision → `StaleRevision { expected, actual }`; MCP passes the revision it read, the UI passes
  `None`.
- **Validation per op**: ports exist, `can_connect`, no cycles (subgraph calls included), constants
  parse and satisfy constraints, `const_only`/`link_only`, interface binds point at existing ports.
- **Change sets.** `Applied.changes: ChangeSet` lists added/removed nodes, changed inputs, changed
  layout scopes, re-typed nodes (an arch variable resolved), changed subgraphs, interface and meta
  flags. The UI invalidates only what changed; MCP returns it.
- **Gestures commit once.** Node/reroute/frame drags, resizes and wire drags are transient UI state;
  one `MoveNodes` / `Connect` is committed on release. Esc discards the gesture; nothing reaches the
  document, so there is nothing to undo. `SetViewport` is never recorded in history.

Edit operations (`EditOp`, JSON `{"op": "<snake_case>", …}`; full list in `ops.rs`): `add_node`,
`remove_nodes` (`reconnect` splices through like bypass), `connect` (replaces an existing link on the
target), `disconnect`, `set_input`, `reset_input`, `insert_on_link`, `set_node_mode`, `set_node_title`,
`set_node_props`, `change_node_version`, `add_variadic_port`, `remove_variadic_port`, `move_nodes`,
`set_node_layout`, `add_reroute`, `move_reroutes`, `remove_reroutes`, `set_route`, `add_frame`,
`update_frame`, `remove_frames`, `collapse_to_subgraph` ("group"), `expand_subgraph_call` ("ungroup"),
`set_subgraph_interface`, `remove_subgraph`, `expose_input`, `unexpose_input`, `expose_output`,
`unexpose_output`, `set_meta`, `set_requires`, `set_bank`, `set_viewport`, `paste` (`at`: where the
fragment's top-left lands, absent keeps its coordinates; ids that collide are remapped and links from
outside the fragment dropped), `restore` (the inverse of structural edits: puts scopes and the interface
back as snapshotted). `set_node_layout` with `layout: null` removes a node's layout. Fragments are
`leaxer.fragment` JSON made by `Session::copy` and carry the subgraphs the nodes call and their layout.
JSON schema: `protocol/edit-transaction.schema.json`.

Collaborators of a session, supplied by the registry crates: `SpecSource` (exact `spec`, plus `versions`
so an older minor resolves to the newest installed minor of its major and an older major runs its
migrations) and `ModelTypes` (`arch_of`, and `status`: present, missing, hash changed, unsupported).
`Session::port_types`, `can_connect` and `Connect` share one typing function over
`leaxer_types::type_node`/`connectable`, so a wire preview never disagrees with the commit; `can_connect`
also answers `No(Mismatch::Cycle)` and `No(Mismatch::Port)` for loops and unknown ports.

## 3. Undo, redo, coalescing, selection

- `History` = two bounded stacks (default 500 entries) of `(transaction, inverse, label, origin,
  selection_before)`. Every op computes its inverse while applying. Undo applies the inverse as a new
  revision with origin `Undo`; redo re-applies. Any new edit clears redo. Undo covers edits from every
  origin.
- **Coalescing**: consecutive transactions with the same `CoalesceKey` (`"set:<node>:<port>:<gesture
  id>"` for slider scrubs and wheel bursts) merge into one history entry until `end_coalescing()` (pointer
  up / focus out) or a different key arrives. One slider drag = one undo step. Merging keeps the first entry's inverse and label; a
  repeated `set_input` on the same port replaces the earlier value, anything else is appended.
- **Selection** (`Item`: node, reroute, frame, link) lives in the session, outside the document and
  outside undo. Undo restores the selection that existed before the undone transaction (undoing a
  paste selects nothing new, undoing a delete reselects the restored nodes). Agents may set the
  selection to point the user at what they changed (`EngineApi::set_selection`, IPC `set_selection`,
  MCP tool `set_selection`; never recorded in history). `RemoveNodes` prunes the selection.

## 4. Validation and diagnostics

`Diagnostic { severity, code, message, scope, node?, port?, hint?, fix? }`. Codes: `type.mismatch`,
`type.arch`, `type.unbound`, `input.required`, `input.range`, `input.choice`, `model.missing`,
`model.hash_changed`, `model.unsupported`, `node.unknown`, `node.deprecated`, `graph.cycle`,
`flow.interface`, `list.length`, `vae.no_encoder`, `capability.missing`, `interface.bind`,
`migration.applied`, `chain.split` (a GPU chain would span environments), `effect.unapproved`,
`effect.in_accept` (a `Retry` body's `accept` depends on a side-effect node), `interface.type` (an
interface input whose type has no constant form, e.g. `Image`), `port.unknown` (a document input or link
names a port its node type does not have).

`Session::validate` raises the codes that can be judged from the document, the node specs and the model
registry: `type.mismatch`, `type.arch`, `type.unbound` (info), `input.required`, `input.range` (with a
clamping `fix`), `input.choice`, `model.*`, `node.unknown`, `node.deprecated`, `port.unknown`, `graph.cycle`
(inside a scope and through subgraph calls), `flow.interface`, `interface.bind`, `interface.type`,
`effect.in_accept` and `migration.applied` (at load). `list.length` (a runtime length check),
`vae.no_encoder` and `capability.missing` (capabilities flow from model files), `chain.split` and
`effect.unapproved` belong to the compiler and engine. The edit ops refuse the same problems up front
(`EditError`, including `InterfaceType` for `interface.type`); `Applied.diagnostics` lists the warnings
and errors an edit newly introduced (a re-typed node whose link no longer fits, a required input that
lost its link), each with its `fix` where one exists.
`fix` is an optional `Transaction` the UI offers as one click and MCP returns as data (e.g. after an
out-of-memory failure: set the FLUX loader's `memory_mode` to `model_offload`).

## 5. Compile

`compile(doc, specs, &CompileOptions) -> Result<Plan, Diagnostics>`. Steps, each its own module:

1. **Resolve** specs; apply interface overrides to bound ports; apply `RunRequest.set` overrides.
2. **Inline** subgraph calls (`@sub/…` and subgraph-implemented plugin nodes) with scoped node paths
   (`n_call/n_inner`).
3. **Modes**: drop muted nodes and what only they feed; rewrite bypassed nodes to pass-throughs.
4. **Type check** with arch binding; insert coercions; check `PortSpec.requires` against capabilities
   propagated from model files (`OutPortSpec.caps_from`).
5. **Lift implicit maps**: a node with `ImplicitMap` coercions becomes a one-node `Map` region; adjacent
   mapped nodes over the same list fuse so a chain runs per element.
6. **Seeds**: `fixed` → value; `increment` → `SeedState::next(graph, path, start)` (+ `run_index`);
   `random` → OS RNG in [0, 2^53). Results go into `plan.seeds` and are written into `plan.resolved` as
   fixed. Persisted in `<data>/seed-state.json`; the CLI shares the store. The same step
   resolves `"auto"` constants of ports with `arch_defaults` from the arch the node's outputs reach
   (`TextEncodeFlux.max_length`), recorded in `plan.resolved` as well.
7. **Constant folding**: `pure` Rust nodes with all-constant inputs run now; links to them become
   constants. Folding sees resolved seeds, so wildcards fold per run.
8. **Prune** to nodes reachable backwards from targets (default: every `output_node`); lazy inputs of
   `Switch`/`If` with constant selectors prune the unselected side.
9. **Cache keys** (§6), topologically.
10. **Placement**: Rust nodes run in-process; Python nodes go to the worker of their plugin's
    environment, picking the highest-priority available `ImplSpec` for the platform.

## 6. Cache keys

```
key = blake3( "leaxer.ck.1"
            ‖ full node type id ‖ impl_hash(plugin)
            ‖ for each input port in name order:
                  port name ‖ ( 0x00 ‖ canonical(constant) | 0x01 ‖ upstream key ‖ upstream port )
            ‖ for each ModelFile constant: its sha256 )
impl_hash(plugin) = blake3( plugin version ‖ host-computed hash of the plugin's source tree
                           ‖ environment lock hash )
```

`canonical()` = msgpack with sorted map keys, minimal-width integers, floats as f64, NFC strings
(`crates/leaxer-compile/src/key.rs`): map keys are NFC-normalised, then sorted by their UTF-8 bytes;
non-negative integers always use the unsigned family and negative ones the signed family; headers use
the smallest width. Constants are interpreted against the port type before encoding
(`canonical_const`), so a `Float` port always encodes a float.
Map elements: `blake3(region key ‖ element index ‖ element key)`. Side-effect nodes and `cache: none`
have no key. Keys never include layout, titles or node ids (moving or renaming keeps the cache warm).
Editing a node's Python code, bumping a dependency, replacing a model file (new hash) or a random seed
all change keys. Disk-cached tensors are stored bit-exact (safetensors in the original dtype), so a
hit equals a miss.

## 7. `EngineApi` (`crates/leaxer-core/src/api.rs`)

| Method | Notes |
|---|---|
| `search_nodes(NodeQuery)` | fuzzy over title/id/category; `accepts` / `produces` filter by type (palette, MCP) |
| `describe_node(NodeTypeRef)` | full `NodeSpec` |
| `list_documents`, `open_document(DocSource)`, `save_document` | `DocSource`: `path` / `new` / `json` / `png` |
| `get_graph(doc) -> (Revision, GraphDoc)` | |
| `edit_graph(doc, Transaction, base, origin) -> Applied` | the only write path |
| `set_selection(doc, SelectOp, origin) -> Selection` | outside undo; emits `selection_changed` |
| `undo`, `redo` | |
| `validate(GraphSource) -> Diagnostics` | `GraphSource`: open doc / inline graph / recipe slug |
| `run(RunRequest) -> Vec<JobId>` | `count` queues N jobs; seeds advance per `run_index` |
| `cancel`, `job_status`, `outputs` | |
| `list_models(ModelQuery)`, `list_recipes` | |
| `request_approval(ApprovalRequest) -> ApprovalDecision` | remembered approvals first (every engine); headless engines then honour the requesting job's CLI grants (`RunRequest.approvals`, origin `cli`) and deny the rest with an explanation ([mcp-cli.md §2](mcp-cli.md)) |
| `subscribe() -> EventStream` | `EngineEvent`s (below) |

`LocalEngine` implements it in-process and adds synchronous accessors for the UI render path
(`with_session`, `registry()`, `models()`) so drawing never awaits. `IpcEngine` (`leaxer-ipc`) implements
it over the app socket. The engine owns a tokio multi-thread runtime; the UI bridges events into GPUI
through an `async-channel` drained by a `cx.spawn` task (progress/preview events coalesced to one
repaint per frame).

`EngineEvent`: `doc_changed {doc, revision, origin, label, changes}` (agent edits appear live through
this), `doc_opened`, `doc_closed`, `selection_changed`, `run {RunEvent}`, `models_changed`,
`recipes_changed`, `approval_requested`, `approval_resolved`. `RunEvent`: `job_queued`, `job_started`,
`node_state {Queued|Cached|Running|Done|Failed|Skipped}`, `node_progress {step, total, activity}`,
`node_preview {RGB8 ≤ 512 px}`, `job_finished {status, outputs, error}`, `worker_state`, `log`.

## 8. Execution

- **Queue.** `Queued → Compiling → Running → Succeeded | Failed | Cancelled`. A job is compiled when it
  reaches the head (latest seed state and model index). GPU jobs run one at a time; jobs of only Rust
  nodes (or fully cached) run immediately alongside.
- **Placement and co-location.** All prototype GPU node families (core pack, detect plugin) share the
  `torch` environment group, so a loader → encode → sample → decode → detail chain lands in one worker
  and tensors never leave the GPU (CUDA IPC is never used, on any OS). An edge that would cross
  environments gets an export/import pair through shared memory and a `chain.split` warning.
- **Executor.** Ready set = nodes whose inputs are available (memory cache, then disk cache; a disk hit
  is imported lazily). Rust nodes dispatch on a blocking pool; worker nodes go to their worker's run
  queue. Regions instantiate bodies per element/iteration/branch/attempt. On `Result`: record values,
  cache, `Release` values whose last consumer finished. On `Failed`: cancel the job's other tasks, keep
  completed results cached so a re-run resumes from the failure point.
- **Run-queue order (model-swap minimisation)**, best first: (1) chain continuation of the task that
  just finished; (2) all required models already resident per the last `ModelState`; (3) same model
  set as the current one; (4) depth-first toward an output; (5) job priority, then FIFO. While the GPU
  is busy, `Prefetch { tier: cpu }` warms the next distinct model set. A FLUX → SDXL graph mapped over
  N prompts runs every FLUX element before one swap to SDXL.
- **VRAM policy.** Before a GPU task whose estimate (weights from registry sizes + `vram_hint_mb`)
  exceeds free VRAM, send `TrimVram`. One worker holds the GPU lease at a time. `memory_mode = auto`
  picks `gpu`, then `model_offload`, then `sequential_offload`; text encoders go to CPU first when that
  alone makes room. `OutOfMemory` in auto mode is retried once with the next more conservative mode,
  then fails with a `fix` suggestion.
- **Cancel.** Queued tasks dropped; running worker tasks get `Cancel` (kill after the grace period);
  Rust tasks stop between items. The job ends `Cancelled` only after every task acknowledged or its
  worker was killed. Produced values stay cached.
- **Side-effect nodes** (`effect` in the spec) are never cached, run only when the request has
  `approve_effects` (and the approval passed), and get `idempotency_key = blake3(graph id ‖ node path ‖
  input keys)`; an effects ledger skips keys that already succeeded. Inside regions an effect node runs
  only on final outputs: in a `Retry` body its task is held until that attempt's `accept` resolves and
  runs only for the accepted attempt (or for the returned last attempt with `on_exhausted: last`);
  rejected attempts never run it, and `accept` may not depend on an effect node (`effect.in_accept`). In
  `Map` and `Loop` bodies it runs per element or iteration once that element's other outputs exist. No prototype node is a side-effect
  node; `SaveImage` is an ordinary output.
- **Determinism.** Seeds are resolved and recorded by the core; noise is drawn on the CPU from an
  explicit generator (worker protocol §Noise), so a seed gives the same composition on any GPU.

## 9. Outputs

`OutputRecord { job, node, port, index, path, mime, bytes, width?, height?, duration_ms?, kind:
saved|preview, manifest }`. Saved outputs go to the configured outputs directory; previews to a
session temp directory removed on exit. Manifest and PNG embedding: [graph-format.md §5](graph-format.md).

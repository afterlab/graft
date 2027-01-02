# Contract: core public Rust API

Code: `crates/graft-graph` (documents, sessions, edits), `crates/graft-compile` (plans, cache keys),
`crates/graft-engine` (jobs, outputs, manifests), `crates/graft-core` (`EngineApi`, events, config,
approvals).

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
  `Applied.id_map` maps requested ids to actual ids; an op that asked for none is listed as `#<op index>`. `Applied.fitting` (provisional): for each Sampler
  the edit wired a model into, the settings that fit that model (`ArchSpec.sampling`) and the `set_input` edits that would give them to the
  inputs that are unset or hold what fitted the model wired before; `Session::with_fitting` adds those edits to a transaction (the app's gestures)
  (a `collapse_to_subgraph` lists its subgraph as `#<op index>:subgraph`). The transaction stored in
  history carries every generated id, so redo recreates exactly the same ids.
- **No-ops.** A transaction that leaves the document unchanged does not bump the revision and is not
  recorded (setting a slider to the value it has is not an undo step). A transaction of only `SetViewport`
  or `SetRunCount` ops bumps the revision but is not recorded and does not mark the document dirty.
- **Optimistic concurrency.** `apply(tx, origin, base)`: when `base` is given and differs from the
  current revision → `StaleRevision { expected, actual }`; MCP passes the revision it read, the UI passes
  `None`.
- **Validation per op**: ports exist, `can_connect`, no cycles (subgraph calls included), constants
  parse and satisfy constraints, `const_only`/`link_only`, interface binds point at existing ports.
- **Change sets.** `Applied.changes: ChangeSet` lists added/removed nodes, changed inputs, links
  added and removed (`links_added` / `links_removed`: `(scope, destination, source)`), changed layout
  scopes, re-typed nodes (an arch variable resolved), changed subgraphs, interface and meta flags. The UI invalidates only what changed; MCP returns it.
- **Gestures commit once.** Node/reroute/frame drags, resizes and wire drags are transient UI state;
  one `MoveNodes` / `Connect` is committed on release. Esc discards the gesture; nothing reaches the
  document, so there is nothing to undo. `SetViewport` and `SetRunCount` are never recorded in history.

Edit operations (`EditOp`, JSON `{"op": "<snake_case>", …}`; full list in `ops.rs`): `add_node`,
`remove_nodes` (`reconnect` splices through like bypass), `connect` (replaces an existing link on the
target), `disconnect`, `set_input`, `reset_input`, `insert_on_link`, `set_node_mode`, `set_node_title`,
`set_node_props`, `change_node_version`, `replace_node` (another type in the place of a node: id, title, place, colour, mode and every
input and output both have by name stay; a value the new type does not take and a wire of another kind go), `add_variadic_port`, `remove_variadic_port`, `move_nodes`,
`set_node_layout`, `set_node_color` (label token or `#RRGGBB`, `null` clears), `set_node_locked`,
`dissolve_nodes` (remove and feed each consumer from the producer of the node's first linked input that
fits it, the bypass rule; one undo step, the new links are in `links_added`), `add_reroute`, `move_reroutes`, `remove_reroutes`, `set_route`, `add_frame`,
`update_frame`, `remove_frames`, `add_note`, `update_note`, `remove_notes` (sticky notes), `collapse_to_subgraph` ("Convert to Subgraph"), `expand_subgraph_call` ("Unpack Subgraph"),
`set_subgraph_interface`, `remove_subgraph`, `expose_input`, `unexpose_input`, `expose_output`,
`unexpose_output`, `set_meta`, `set_requires`, `set_bank`, `set_viewport`, `set_run_count` (the app's Run count, 1 to 9999, in `layout.root.run_count`), `paste` (`at`: where the
fragment's top-left lands, absent keeps its coordinates; ids that collide are remapped and links from
outside the fragment dropped), `restore` (the inverse of structural edits: puts scopes and the interface
back as snapshotted). `set_node_layout` with `layout: null` removes a node's layout; a `width` or `height` that is not a positive
number is refused with `EditError::InvalidSize` (a node resize in the UI is one `set_node_layout`). `set_node_title` is
"rename". A **locked** node (`NodeLayout.locked`) refuses `move_nodes`, `remove_nodes`, `dissolve_nodes`
and a `set_node_layout` that keeps it locked at another position, with `EditError::Locked` ("node … is
locked; unlock it before moving or deleting it (node.locked)"); colour, title, mode, inputs and grouping
stay editable. Undo and redo replay without the lock check (they restore recorded states).
`set_subgraph_interface` sets a subgraph's sockets, in order. A socket keeps its wires and values inside the subgraph
and on every node that runs it (calls, and flow nodes with it as a body) while its name is listed or while
`renamed_inputs` / `renamed_outputs` (old name → new name) says what it is called now; the wires of a socket that is gone
end, all in one undo step. It is refused when a flow node with this body could no longer run, with the reason.
`graft_graph::socket_edit` plans the ops for adding, removing, renaming or moving one socket (unique names, the `state_`
and `collect_` prefixes of a Loop body, both bodies of an If), and `socket_loss` counts the wires a removal ends.
`connect`, `disconnect` and `set_route` accept `$out:<output>` as the destination inside a subgraph.
`add_variadic_port` adds an empty part after the last one; `remove_variadic_port` takes one out and moves the later ones
up with their wires and values, never below the port's minimum; `disconnect` on a part leaves it empty in its place.
`collapse_to_subgraph` names each interface input after the inner port it feeds and each output after
the inner port it reads (`clip`, `conditioning`), with `_2`, `_3` only on a clash, and lists both in the
canvas order of the sockets they replace (top to bottom), so the call's wires do not cross. Fragments are
`graft.fragment` JSON made by `Session::copy` and carry the subgraphs the nodes call and their layout.
JSON schema: `protocol/edit-transaction.schema.json`.

Collaborators of a session, supplied by the registry crates: `SpecSource` (exact `spec`, plus `versions`
so an older minor resolves to the newest installed minor of its major and an older major runs its
migrations) and `ModelTypes` (`arch_of`, and `status`: present, missing, hash changed, unsupported).
`Session::port_types`, `can_connect` and `Connect` share one typing function over
`graft_types::type_node`/`connectable`, so a wire preview never disagrees with the commit; `can_connect`
also answers `No(Mismatch::Cycle)` and `No(Mismatch::Port)` for loops and unknown ports.

## 3. Undo, redo, coalescing, selection

- `History` = two bounded stacks (default 500 entries) of `(transaction, inverse, label, origin,
  selection_before, key)`. Every op computes its inverse while applying. Undo applies the inverse as a new
  revision with origin `Undo`; redo re-applies. Any new edit clears redo. Undo covers edits from every
  origin.
- **Coalescing**: consecutive transactions with the same `CoalesceKey` (`"set:<node>:<port>:<gesture
  id>"` for slider scrubs and wheel bursts) merge into one history entry until `end_coalescing()` (pointer
  up / focus out) or a different key arrives. One slider drag = one undo step. Merging keeps the first entry's inverse and label; a
  repeated setter on the same target (`set_input` on one port; `set_node_color`, `set_node_locked`,
  `set_node_title` or `set_node_layout` on the same nodes; `update_frame` on one frame) replaces the
  earlier value (a colour-picker scrub is one entry), anything else is appended.
- **Turns**: the edits of one turn of the assistant carry `CoalesceKey::turn(id)`. They are one entry also when
  `end_coalescing()` came between them; an edit of the user's in between starts a second one, while what Graft
  itself edits meanwhile (origin `system`: the models a download brought) joins the turn. An entry keeps its key:
  `LocalEngine::turn_edits` says where a turn's edits are (`Newest`, `Undone`, `Older`, `None`), `undo_turn` and
  `redo_turn` step only when the next step is that turn's.
- **Selection** (`Item`: node, reroute, frame, link) lives in the session, outside the document and
  outside undo. Undo restores the selection that existed before the undone transaction (undoing a
  paste selects nothing new, undoing a delete reselects the restored nodes). Agents may set the
  selection to point the user at what they changed (`EngineApi::set_selection`, IPC `set_selection`,
  MCP tool `set_selection`; never recorded in history). `RemoveNodes` prunes the selection.

## 4. Validation and diagnostics

`Diagnostic { severity, code, message, scope, node?, port?, port_label?, hint?, fix? }` (`port` is the port name, always set when the message is about a port; `port_label` the label its node type declares for it, filled in by `validate` and compile). Codes: `type.mismatch`,
`type.arch`, `type.unbound`, `input.required`, `input.range`, `input.choice`, `model.missing`,
`model.hash_changed`, `model.unsupported`, `model.wrong_loader` (the file is of a family this node does not load and an installed node
does: the message names it and `fix` is a `replace_node`), `node.unknown`, `node.deprecated`, `graph.cycle`,
`flow.interface`, `list.length`, `vae.no_encoder`, `capability.missing`, `interface.bind`,
`migration.applied`, `chain.split` (a GPU chain would span environments),
`file.missing` (an input file a `File` constant names cannot be found: compile and `validate`, with a Locate `fix` when a copy is in an open document's input store), `file.hash_changed` (`validate`: the file's content differs from its recorded `sha256`), `bank.hash_changed` (compile, a warning: a bank file the document references differs from its recorded `sha256`),
`fold.failed` (compile: a pure Rust node with constant inputs cannot run, e.g. a wildcard naming an unknown bank or a division by zero; reported only when something still reads the node, so a `Switch` that does not select it hides it),
`node.unavailable` (no implementation of the node can run here: no environment for its plugin, or only
declared worker kinds), `seed.per_call` (info: a seed inside a subgraph called several times resolved
differently per call; the values are in `plan.seeds`),
`effect.in_accept` (a `Retry` body's `accept` depends on a side-effect node), `interface.type` (an
interface input whose type has no constant form, e.g. `Image`), `port.unknown` (a document input or link
names a port its node type does not have), `output.hidden` (a link reads an output that its node does not have with the settings it has now: the
link stays, the message names the setting and `fix` sets it; `validate` and compile).

The editor types nodes as the compiler does: a flow node (`ports_from`) has the ports
`graft_graph::flow_ports` derives from its body subgraphs (a body that does not fit is `flow.interface`),
and a plugin's subgraph node (`FaceDetailer`, served by `SpecSource::subgraph_node`) has its document's
interface inputs as inputs and its interface outputs, typed by what they read inside the document (an input
without a default whose bound inner ports may all stay unset is optional, as the compiler treats it;
`graft_graph::resolve_spec` gives that spec, and `describe_node` returns it).
`Session::validate` raises the codes that can be judged from the document, the node specs and the model
registry: `type.mismatch`, `type.arch`, `type.unbound` (info), `input.required`, `input.range` (with a
clamping `fix`), `input.choice`, `model.*`, `node.unknown`, `node.deprecated`, `port.unknown`, `output.hidden`, `graph.cycle`
(inside a scope and through subgraph calls), `flow.interface`, `interface.bind`, `interface.type`,
`effect.in_accept` and `migration.applied` (at load). `list.length` (a runtime length check),
`vae.no_encoder` and `capability.missing` (capabilities flow from model files), `chain.split`,
and `type.unbound` as an error (a link reading an output whose type is still
unknown, types.md `type_node_consts`; not reported when the producing node has an error or is untyped
because of one, so a missing model gives one line, not one per node after its loader) belong to the
compiler and engine. `EngineApi::validate` is the pre-flight of a run: `Session::validate`, the input
files, and the compile a run of every output makes (folding included), one diagnostic per code and place
at its highest severity, so a graph without errors is not refused by `run` and `model.missing` is an
error in both. The edit ops refuse the same problems up front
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
6. **Seeds**: `fixed` → value; `increment` → `JsonSeedState::next(graph, path, start)` (+ `run_index`);
   `random` → OS RNG in [0, 2^53). Results go into `plan.seeds` and are written into `plan.resolved` as
   fixed. Persisted in `<data>/seed-state.json` (`start`, `last`, and since 0.1.7 `free`: seeds given back by runs that never started); the CLI shares the store. The same step
   resolves `"auto"` constants of ports with `arch_defaults` from the arch the node's outputs reach
   (`TextEncodeFlux.max_length`), recorded in `plan.resolved` as well.
   (Asset nodes became loaders before step 4; names of assets in prompts become references after step 7: §11.)
7. **Constant folding**: `pure` Rust nodes with all-constant inputs run now; links to them become
   constants. Folding sees resolved seeds, so wildcards fold per run. A node that an implicit map runs per item is not folded.
8. **Prune** to nodes reachable backwards from targets (default: every `output_node` and every node with
   an `effect`); lazy inputs of
   `Switch`/`If` with constant selectors prune the unselected side.
9. **Cache keys** (§6), topologically.
10. **Placement**: Rust nodes run in-process; Python nodes go to the worker of their plugin's
    environment, picking the highest-priority available `ImplSpec` for the platform.

Details (`crates/graft-compile`, one module per step; flow bodies run the same steps):

- **Options.** `CompileOptions` carries the targets, interface overrides (`inputs`), `node:port`
  overrides on root nodes (`set`, CLI `--set`), the seed state and `run_index`, a `ModelResolver`, the
  input files (`files: &InputDir`; `InputDir::new(<document input folder>)` reads relative paths
  from that folder and absolute paths as they are, re-hashing a file when its size or modification time
  changes), a `Folder`, the implementation hash of every plugin and the environment of every Python plugin
  (`environments`, from the supervisor's plan). Older majors are migrated first (`migration.applied`).
  Errors come back as `Err(Diagnostics)` (warnings included); a plan carries its warnings. A model file
  the resolver does not know is an error here (`model.missing`), since the run could not load it.
- **Exact sizes** (`sizes.rs`, after the second pruning). A node that makes a latent from a size (`width` and `height`, or a
  size preset) may ask for one the family does not sample: the sides are not a multiple of its `size_step` (types.md §2). The
  node then gets the next size up and the decoder that reads the latent gets the asked size as `crop_to`, a centre crop. One place
  for every way to ask: a preset, an interface input, `set`, a constant on the node or a wired one, in the graph or in a flow body.
  A size the family samples, a `crop_to` the document sets and a decoder without `crop_to` are left as they are.
  `plan.resolved` keeps the size that was asked for. A picture decoded, encoded again and sampled a second time is not followed
  past its first decoder.
- **Pruning twice.** Nodes no target reaches are dropped before the type check, so a half-built or
  unused branch never blocks a run, and again after folding. A pruned node is not run, not checked and
  reports nothing: the diagnostics of inlining (`node.unknown`, `graph.cycle`, `flow.interface`,
  `port.unknown`) wait until pruning and are kept only for needed nodes (a node that could not be
  inlined is needed when a needed node reads it, when it is an output or side-effect node, or when its
  type is unknown and nothing reads it). The editor's document validation still reports every node; the
  app shows a missing required input there as a calm socket ring, never as an error band.
- **Subgraph nodes** come from `SpecSource::subgraph_node` (the registry parses each `subgraph_nodes`
  document at load). The caller's inputs (else the interface defaults) override the inner inputs the
  document's `interface` binds; its interface outputs are the call's outputs. A muted or bypassed call is
  not inlined: a stand-in node with the call's interface as ports takes its place.
- **Modes.** A muted node is removed, then every node fed only by removed nodes or losing a required
  input to them; an optional input is simply left out (a muted negative encode drops the sampler's
  `negative`). A bypassed node's outputs read its first input (spec order) whose type fits without a map;
  a bypassed output that is read but has no such input is a `type.mismatch`.
- **Type check** uses `type_node` over the inlined graph (the editor's rule). Capabilities flow from model
  files through `caps_from` (and through whole-type-variable outputs such as `Switch`); a `Vae` lacking
  `encoder` is `vae.no_encoder`, any other missing capability `capability.missing`. Model-handle outputs
  carry the files behind them per handle kind (a LoRA's `clip` carries the text encoders and the LoRA), which
  gives `ResolvedResources.models` and `model_bytes`. Inside a flow body a parameter carries the capabilities
  and model files of the outer value bound to it, so a decoder-only VAE passed into a `Map` body whose
  `VAEEncode` reads it is `vae.no_encoder` too, and body nodes list the models behind their parameters.
- **Implicit maps.** A mapped node becomes a `Map` region; a mapped node whose element-wise inputs all come
  from one region joins it when every link from the region is element-wise and none of its other inputs
  depends on the region. The region node is `<first member path>[map]` of type `graft.flow@1.0/Map`;
  outside values become parameters `in<k>` (`over` lists the element-wise ones, the rest are passed whole)
  and member outputs read outside become `out<k>` (lists).
- **Flow nodes** take their ports from `graft_graph::flow_ports` (body interface; `Map` `over` inputs and
  outputs become lists, `Loop` `collect_*` outputs lists, `Retry` drops the body's `attempt`, `seed` and
  `accept` and adds `attempts`). Bodies compile into `Region { kind, body, bindings }` with node paths
  `n_flow/n_inner` (`n_if/then/n_inner`); `bindings` maps body parameters to outer values. An `If` with a
  constant `cond` compiles only the chosen body and reads only the inputs it uses, so the other branch's
  exclusive upstream is pruned. An output of a body that no node makes is in `Body.given`: a constant, or a parameter it hands on (one
  nobody gave a value is left out).
- **Seeds.** `plan.seeds` is keyed by node path (`path:port` for a node with several seed inputs). The
  JSON seed store (`JsonSeedState`) returns the start value the first time (or after the document's start
  changed) and one past the last committed value afterwards; the engine commits a job's seeds as soon
  as it has compiled it (before the next job compiles, also when the job then waits for the worker slot). `auto` follows the node's arch-typed outputs downstream until a consumer binds the receiving
  port's variable to a variant (family-level bindings pass through); one variant takes its most specific
  `arch_defaults` key, none or several the family key. The value is converted to the port type
  (`512` on a `String` port is `"512"`); an explicit value always wins.
- **Folding.** `Folder::fold` runs a `pure` Rust node whose inputs are all constant (targets are never
  folded) and answers `Ok(Some(outputs))`, `Ok(None)` (leave it to run time) or `Err(why)` (`fold.failed`); `Folder::want` tells which lazy inputs a node with constant eager inputs will read (`Switch`),
  and the others are dropped.
- **Plan.** `PlanNode.inputs` lists every input the node reads, spec defaults included, constants
  interpreted against the port type; `coercions` names the links that need `IntToFloat`, `SeedToInt` or
  `IntToSeed`; `ty` is the installed version the reference resolved to. `Plan.render()` prints a plan.

## 6. Cache keys

```
key = blake3( "graft.ck.1"
            ‖ full node type id ‖ impl_hash(plugin)
            ‖ for each input port in name order:
                  port name ‖ ( 0x00 ‖ canonical(constant) | 0x01 ‖ upstream key ‖ upstream port )
            ‖ for each ModelFile constant: its sha256 )
impl_hash(plugin) = the plugin's version, source tree and environment lock; for a Python plugin also the
                    SDK's code and the same of every plugin it requires ([plugin-manifest.md §6](plugin-manifest.md))
```

`canonical()` = msgpack with sorted map keys, minimal-width integers, floats as f64, NFC strings
(`crates/graft-compile/src/key.rs`): map keys are NFC-normalised, then sorted by their UTF-8 bytes;
non-negative integers always use the unsigned family and negative ones the signed family; headers use
the smallest width. Constants are interpreted against the port type before encoding
(`canonical_const`), so a `Float` port always encodes a float.
Encoding: strings (type id, impl hash, port names) are canonical msgpack strings; each input is
tagged `0x00` constant, `0x01` link (32-byte upstream key and port) or `0x02` region parameter (its
name; bodies are keyed independently of the element they run on); `0xff` precedes the model hashes. A
`ModelFile` constant is encoded as `{kind, sha256}` with the resolved hash (`name:<name>` when unresolved),
so renaming a file keeps the cache warm. A `File` constant (also inside a list) is encoded as `{path, sha256}`
with the SHA-256 the compiler reads from the file (`CompileOptions.files`), whatever hash the reference
carried, so an input edited in place changes its key and everything downstream; the plan's constant carries
that hash too. A file that cannot be read is `file.missing`.
Map elements: `blake3(region key ‖ element index ‖ element key)` (`graft_compile::element_key`). A region
node's key is `blake3(tag ‖ "region" ‖ type ‖ impl hash ‖ canonical(settings) ‖ body digests ‖ inputs)`,
a body digest covering its node hashes and outputs (implicit maps use the type `graft.flow/implicit-map`
and no impl hash). Side-effect nodes, `cache: none` and every node reading from them have no key (their
hash is still computed, so region digests cover them). A region node (flow node or lifted implicit map)
has no key when its body, or a region nested in it, holds a side-effect node, or when an output it hands
back has no key: a cache hit on the region would skip the effect or replay a non-deterministic value. The idempotency key is
`blake3(graph id ‖ node path ‖ node hash)`; the hash covers the input keys. Keys never include layout, titles or node ids (moving or renaming keeps the cache warm).
Editing a node's Python code or that of a plugin it requires, bumping a dependency, replacing a model file (new hash) or a random seed
all change keys. Disk-cached tensors are stored bit-exact (safetensors in the original dtype), so a
hit equals a miss.

## 7. `EngineApi` (`crates/graft-core/src/api.rs`)

| Method | Notes |
|---|---|
| `search_nodes(NodeQuery)` | fuzzy over title/id/category, plugin subgraph nodes included; `accepts` / `produces` filter by type (palette, MCP, `graft nodes list`) |
| `describe_node(NodeTypeRef)` | full `NodeSpec` |
| `list_documents`, `open_document(DocSource)`, `save_document` | `DocSource`: `path` / `new` / `json` / `png`; a `path` ending in `.zip` opens a workflow bundle, a `path` to a PNG restores the graph it carries; saving makes input files portable (graph-format.md §2). `DocInfo.recipe` (since 0.1.7): whether the document is a published recipe at its `revision` |
| `close_document(doc)`, `set_active_document(doc)` | several documents (tabs) are open at once, each with its own history; closing the active one activates the newest remaining |
| `locate_file(doc, FileTarget, file, origin) -> Applied` | Locate for `file.missing`: points a `File` input (`scope`, `to`, list `index`) at a picked file |
| `export_workflow(doc, target) -> BundleReport`, `import_workflow(bundle, dest?) -> DocId` | portable bundles (`.zip` or folder) with every input file |
| `get_graph(doc) -> (Revision, GraphDoc)` | |
| `edit_graph(doc, Transaction, base, origin) -> Applied` | the only write path |
| `set_selection(doc, SelectOp, origin) -> Selection` | outside undo; emits `selection_changed` |
| `undo`, `redo` | |
| `validate(GraphSource) -> Diagnostics` | `GraphSource`: open doc / inline graph / recipe slug |
| `run(RunRequest) -> Vec<JobId>` | `count` (1 to `MAX_RUN_COUNT` = 9999, else refused) queues N jobs; each job compiles shortly before it starts (§8), so a random seed is drawn per run and an increment seed advances by one per run; fixed seeds stay |
| `cancel`, `job_status`, `outputs` | the previews of a finished job asked for stay for five minutes (§8 Storage) |
| `list_outputs(OutputQuery) -> OutputsPage`, `mark_outputs(paths, OutputMark?)` | the saved outputs of the folders the Outputs panel lists, newest first (`mark?: keep, reject, unmarked`, `limit` 1 to 500), with `total`, `kept`, `rejected` and `unmarked`; a mark is `keep`, `reject` or none. Marks are in `output-marks.json` of the UI data folder and hold for the file as it was when marked (its time of writing), so a new file of the same name has none. No file changes. Over IPC since 1.2 |
| `storage() -> StorageState` | measured now: `temp` and `cache` `{bytes, limit}`, `keep_free`, `free` and `paused? {reason: disk_space\|user\|agent\|fault, message, folder, free, needed, fault?: {job, worker?, why, error}}` (§8 Storage; `folder` is empty and the numbers are 0 for a pause somebody made and for a fault) |
| `clear_storage(StoragePart) -> StorageCleared` | `temp`: the temporary files nothing uses; `cache`: the whole disk cache; `{bytes, after}`. Saved outputs are never touched |
| `queue(QueueAction, Origin) -> QueueStatus` | `status`, `pause` (the run that goes ends, no other starts; waiting runs keep their places) or `resume`; answers `{paused?, running, waiting}`. An agent (origin `mcp`) cannot end a pause the user made (`Denied`). One pause for every reason: a pause for disk space ends by itself, one somebody made and one for a fault last until somebody resumes |
| `check_run(GraphSource) -> RunCheck` (`LocalEngine` only) | what a run would be refused with, and `varies`: whether two runs of it would differ (none: not known) |
| `hold_runs(jobs)`, `held_runs()`, `prepare_back(jobs, doc)`, `bring_back(jobs)`, `let_go(jobs)`, `kept_open(job)`, `must_prepare(jobs)` (`LocalEngine` only) | runs of the user that were stopped but kept: `hold_runs` stops and keeps them, `bring_back` queues them again with their seeds and places in the batch, each once; the seeds of a held run stay its own, so that runs started meanwhile count past them, and `let_go` frees them in the session that held it. They are written to `<data>/ui/open-runs` as they are queued, so a run that had not ended when the app closed or crashed is held at the next start; nothing starts by itself. Runs of agents and of `graft run` are not kept |
| `set_storage_limits(StorageLimits)`, `storage_limits()`, `queue_pause()`, `hold_files(owner, paths)`, `job_snapshot(job)` (`LocalEngine` only) | new limits hold at once; `job_snapshot` is `job_status` for the app's own views, which keeps no file |
| `list_models(ModelQuery)`, `list_recipes` | |
| `list_variables() -> Vec<VariableName>` | `{name, secret, set}` of every variable (`graft_core::Variables`); never a value |
| `request_approval(ApprovalRequest) -> ApprovalDecision` | remembered approvals first (every engine); headless engines then honour the requesting job's CLI grants (`RunRequest.approvals`, origin `cli`) and deny the rest with an explanation ([mcp-cli.md §2](mcp-cli.md)) |
| `model_state() -> MemoryState` (these five are `LocalEngine` methods, not `EngineApi`: only the app calls them) | the memory picture for the status bar and the resident-model card: `vram` and `ram` `{used, total}` (VRAM `None` while no accelerator worker runs), `models[{env, key, label, arch, tier: gpu\|cpu\|mmap, bytes, in_use, residency}]`, `pinned_host_bytes`, `results {entries, ram_bytes, vram_bytes, ram_limit, vram_limit}` (what the memory cache holds, §8 Caches); from the live workers' last `model_state` reports |
| `free_vram(mode, target_free_gb?) -> FreeReport` | Run menu → Free VRAM: `offload` \| `unload` \| `trim` (to `target_free_gb` free) in every live worker; models in use or kept loaded stay; `FreeReport {mode, before, after, freed_bytes, moved}` (`freed_bytes`: the sizes of the models that moved, not the change in free VRAM, which other processes also move) |
| `unload_all() -> UnloadReport` | Run menu → Unload All Models: every model not in use, kept-loaded ones included; `UnloadReport {unloaded, after}`: the models that left and the memory picture afterwards (what is still held) |
| `clear_results() -> ClearReport` | Run menu → Clear Results: drops the results in the memory cache, except those a running job needs; `ClearReport {entries, ram_bytes, vram_bytes, after}`. The disk cache stays |
| `unload_model(env, key)` | the unload button of one resident model (`ResidentModel.env`, `.key`) |
| `list_plugins() -> Vec<PluginInfo>` | every plugin: name, version, origin (`builtin` / `pack` / `user`), install source (`git` / `path` / `link`, location, commit), Python environment and its state, node count, `active`, issues per plugin (manifest problems, disabled reason) |
| `reload_plugins(ReloadOptions { plugins, regenerate }) -> ReloadReport` | re-reads every plugin folder; manifests whose code changed (`code_hash`, `manifest_hash`) are rebuilt first with `python -m graft build-manifest` in the plugin's environment (in the plugin folder only under `<data>/plugins`; for built-in packs and configured plugin folders into `<data>/manifests/<folder>-<path hash>/graft-plugin.json`, which the registry loads while the folder's own manifest is out of date); the node registry is replaced (`SharedRegistry`: open documents, `describe_node`, `validate` and the runtime see the new specs at once); the workers of changed plugins are stopped so the next run starts them on the new code (not while a job runs: reported as an issue). The report lists added / updated / removed plugins, rebuilt manifests, stopped workers and every manifest problem per plugin. Emits `plugins_changed` |
| `add_plugin(AddPlugin { source, link, version?, commit?, replace, pin, origin }) -> PluginAction` | a git source (git path, URL, local repository; §7a) is resolved, agreed to and fetched into the commit-addressed store and activated in `plugins.lock`; a plain folder is copied into `<data>/plugins/<plugin name>/` (`link`: symlinked) with `.graft-source.json` recording where it came from. The environment is built through the usual approval at the first run (or `graft env sync`); installing never downloads Python packages by itself |
| `update_plugin(name)`, `remove_plugin(name)` | git: the newest version the recorded request allows (asks through the approval queue; the CLI and the app resolve and ask themselves, then call `add_plugin` with `replace`); remove takes it out of `plugins.lock` (the store keeps the files). A pinned plugin, or one installed at an exact tag or commit, is left as it is: the answer carries `PluginAction.note` saying so (the sentence `graft plugin update` prints), not an error. Folders: copy again from the recorded source; remove deletes the folder and the environment nobody else uses. Only plugins installed by the user can be updated or removed |
| `plugin_versions(source) -> PluginVersions`, `resolve_plugin(ResolvePlugin { source, version? }) -> ResolvedPlugin` | the tags and branches of a repository; what a version resolves to (`repo`, `subdir`, `url`, `resolution {requested, tag?, branch?, commit}`, `in_store`) without installing |
| `plugin_capabilities(CapabilityRequest { source, commit }) -> PluginCapabilities`, `plugin_gc(apply, origin) -> PluginGcReport` | what the plugin at that commit can do (fetched into the store, read, never run; information inside the one install consent; a denied install removes what it fetched); the store versions nothing uses, deleted only with `apply`, with no approval from any origin (UI and CLI show the list first) |
| `check_plugins(GraphSource) -> PluginCheck`, `sync_plugins(PluginSync { graph, approved, origin }) -> SyncReport` | the plugins a workflow records that are missing or different (with the exact install command); install them exactly as recorded, after one question |
| `export_workflow_with(doc, target, ExportOptions { vendor_plugins, assets, leave_assets })` | `export_workflow`, optionally carrying the git plugins' sources; `assets` says whether the files of the assets it names go along, `leave_assets` names those that stay out all the same ([graph-format.md §2](graph-format.md)) |
| `rename_document(doc, name) -> PathBuf` | renames a saved workflow's file in its folder as its tab's Rename does (the app's tab does it when a window holds the document: `LocalEngine::set_renamer`); the document stays as it is and nothing goes into Undo. Refused for a document without a file (its title is its name: `set_meta`), a shipped example, a taken name and a name no file can have. The caller asks first (`rename_file` approval) |
| `list_declared_models() -> Vec<DeclaredModelInfo>` | every model the loaded plugins declare (`PluginManifest.models`): plugin, the declaration, install name, content hash, the installed copy's name if any, whether it is downloading, and its `DownloadPlan` (files done or partial, bytes left, free space on the model folder's drive, source label and page, licence, gated); `card` (since 0.1.5): the id of the card that names it |
| `list_model_cards() -> Vec<ModelCardInfo>` (since 0.1.5) | the model library in one call: every card of the loaded plugins (`PluginManifest.cards`), and a plain one in the section `other` for each declared model that no card names and no workflow of a card asks for. Per card: plugin, id, title, maker, section, summary, tags, pick, licence and the strictest `terms` of what the recommended version needs, extras, `recommended` (index), installed, `ready` (its workflow has everything), downloading, `needs_token`. Per version: label, its models, the `parts` its template needs besides them, `bytes`, `download_bytes` (what is left of both), `card_bytes` (the graphics card it fits on), `fit` (`fits`, `slower`; without a graphics card `processor` for one that is small enough to run without, else `no_card`), `why`, installed, `missing` (inputs no plugin has a file for), template. Which version is recommended follows the rule of the downloads: the largest that fits. To prepare a template with another version than its own first choice, give `prepare_workflow` the version's models in `instead` |
| `installed_models() -> InstalledModels` (since 0.1.5) | what is on this PC: `models` (the installed cards of the library with the places of their files, `own` and shared `parts`), `files` (each file or model folder once: path, name, title, kind, arch, dtype, bytes, sha256, declared, folder, `kept: read_only \| comfy_ui \| link`, `last_used_ms`, the `preview` beside it, `used_by` (open documents and saved workflows, from the scan the assets use too), `in_run`), `same` (files with the same content, by hash; two names of one file are none), bytes, free_bytes, `downloads` (Graft's own folder), `hashing {files_left, bytes_left, held, stopped}` (held while a job goes; `LocalEngine::set_hashing` stops it and lets it go on), `since_ms` (since when uses are noted, in `<data>/model-use.json`) and `trash` |
| `trash_models(TrashModels { files, title, origin }) -> TrashReport`, `restore_models(id) -> TrashedModels` (since 0.1.5) | moves model files with their notes and picture to the system's trash and back. What is `kept` stays, from every origin, with the reason in `stayed`; an agent's request asks (`trash_models` approval), the app asks by itself when an open workflow or a run uses a file. A move never copies across disks: each file goes to the trash of its own disk, and stays when there is none. A file that came into the place of a trashed one is never written over. The record is `<data>/model-trash.json`; both send `models_changed` |
| `download_models(ModelDownloadRequest { plugin, model?, origin, approvals, asked }) -> ModelDownloadReport` | downloads one declared model (or every missing one of the plugin) into the download folder (`download_folder()`: `[models] download_dir`, default `<data>/models`, always one of the registry's roots; `set_download_folder` changes it while the engine runs and sends `folders_changed`). Per model: a disk-space check (the bytes left plus a margin), then an `ApprovalKind::Download {url_or_repo: source, bytes, license, link, gated}` approval (remembered approvals, Preferences > Agents and Approvals, the app's dialog, or a CLI grant with origin `cli`; headless MCP is denied unless "Agent actions" allows it; origin `ui` with `asked: true` is the app's Download click and needs none), then, for a gated model only, the user's Hugging Face token from the OS keychain (`graft` / `huggingface-token`; sent to huggingface.co only, never written to a workflow, a config file, an event or a log), then the files: resumable (HTTP range requests on `.part` files in a hidden staging folder next to the destination, kept across runs), retried after dropped connections, each checked against its size and sha256 (a part that does not verify is fetched once more from scratch), and moved into place in one rename once all verified. Progress streams as `model_download` events; afterwards the registry rescans and records the known content hash. Outcomes carry the installed path, `skipped` (already installed) or a `DownloadError {kind: offline \| proxy \| tls \| network \| unauthorized \| not_found \| checksum \| disk_full \| io \| cancelled \| other, message}` whose message says what to do |
| `cancel_model_download(plugin, model) -> bool` | stops a running download; what arrived is kept and the next download resumes it |
| `prepare_plan(PrepareRequest { source, origin, skip, instead, then_run, turn, approvals, asked }) -> PreparePlan` | what a workflow needs before it can run (§8b); changes nothing |
| `prepare(PrepareRequest) -> Preparation` | asks once for the whole list, then downloads in the background and fills the inputs in; returns when the work has begun, or with the one that runs for this workflow already |
| `prepare_control(id, PrepareAction) -> Preparation`, `list_preparations() -> Vec<Preparation>` | pause, resume (also Retry) and cancel; every preparation since the start and those that were not over before it |
| `card_views(doc) -> CardViews` | the cards of a workflow as its window drew them last, by scope and node: `{size?, down?, picture?}`, and how much taller its frames are drawn. Empty without a window; a node that changed since has no `size`. The window tells them with `LocalEngine::set_card_views`. Default: empty |
| `asset_report(RunRequest) -> AssetReport` | what the names of assets become in a run, without running (§11). Provisional |
| `asset_call(AssetCall) -> AssetReply` | one call on the user's library of assets; clients use the methods of `engine.assets()` (§11). Provisional |
| `check(CheckRequest) -> CheckReport`, `read_graph`, `describe_subgraph`, `changes_since`, `preview_edit`, `edit_changes`, `undo_edit`, `find_models`, `import_model`, `find_results`, `list_runs`, `control_runs`, `run_log`, `memory`, `open_workflow`, `copy_document`, `compare_document`, `list_workflows`, `put_away` (since 0.1.6) | §12 |
| `subscribe() -> EventStream` | `EngineEvent`s (below) |

### 7a. Git plugin sources (`crates/graft-core/src/gitsrc/`, `local/gitplug.rs`, `local/requires.rs`)

- **Identity** is the git path: `github.com/owner/repo` (the shorthand `owner/repo` means GitHub; a longer GitHub path is `owner/repo` plus a folder), any `host[:port]/path`, an optional `//subdir` naming the plugin's folder inside the repository, or a `file://` URL for a local repository. Full URLs (`https`, `http`, `ssh`, `git`, scp-like `user@host:path`) are accepted and reduced to `host/path`; the fetch URL is recorded beside the identity only when the identity does not imply it (`https://<host>/<path>`, plain `http` for a loopback host). A local repository path becomes its `file://` URL. Sources starting with `-`, other transports (`ext::`) and `..` are refused.
- **Versions**: `latest` (newest release tag `vX.Y.Z`, else the default branch), `v1` / `v1.2` (newest tag of that major or minor; release tags before pre-releases), an exact tag, a branch, or a commit (an abbreviated one is found by fetching the history). Every install is recorded as an exact commit (and the tag or branch it was chosen through).
- **Store**: `<data>/plugins/store/<host>/<path>@<commit>/` holds the repository's files at that commit, without `.git`, files read-only, never changed after it is written; several commits of one repository sit side by side and two plugins of one repository share the entry. `<host>/<path>` is that of the address it is fetched from. Content hash: `sha256:` over every file (sorted `/` path, length, bytes; `__pycache__` and `.pyc` left out). Since 0.1.7 `<path>@<commit>.origin` beside the folder (JSON: `hash`, `address`, `commit`) says that Graft fetched it; an entry without one, or whose files have another hash, is not "in the store" and is fetched anew at its next install. Files that an active plugin runs are not replaced: the install is refused and names that plugin. The hash a workflow records does not decide about files from the repository; the commit does. A fetched tree that holds no plugin at the named folder is removed again.
- **`<data>/plugins/plugins.lock`** (JSON, `format: graft.plugins-lock`, `version: 1`): `plugins.<plugin name> = {source, url?, version (requested), tag?, branch?, commit, hash, pinned?, installed, bundle?}`. `bundle` (since 0.1.7): the code came out of the bundle of that name and lies in `<data>/plugins/from-bundles/<hash>/`, not in the store. It is the active set: the registry loads each entry's folder (`Config::plugin_roots`); nothing else in the store is loaded. One version per plugin name is active at a time; switching to a version already in the store needs no network.
- **Fetching**: `git ls-remote --symref` to resolve; then `git init --bare` (empty template, so no hooks), `git fetch --depth 1 <url> <commit>` (falling back to fetching all branches and tags when the server refuses a commit or for abbreviated commits), `read-tree` + `checkout-index`. Git runs with `GIT_TERMINAL_PROMPT=0`, no askpass, `ssh -o BatchMode=yes`, `GIT_ALLOW_PROTOCOL=https:http:ssh:git:file`, `protocol.ext.allow=never`, no submodules, LFS smudging off, and a timeout (60 s list, 600 s fetch, `GRAFT_GIT_TIMEOUT` overrides); nothing from a fetched repository is executed during resolution or fetching. The store's manifests are never regenerated (a stale committed manifest is a warning naming the author's fix).
- **Consent**: installing third-party code always asks. The app's Plugins window and prompt and the CLI resolve first, show repository, version and commit, ask, and send `AddPlugin.commit` with origin `ui` / `cli`; the engine then installs exactly that commit (it fails when the version no longer resolves to it). Any other request (MCP, `update_plugin`) goes through the approval queue (`install_plugin`, summary `<source> <version> (commit <c>)`, where the recorded `url` stands for the source when the source does not imply it): the app asks, a headless engine denies with the `graft plugin add <source>@<commit>` command.
- **Workflows**: saving (`save_document`, the app's Save, export) records each plugin the document's nodes use in `requires.plugins` (graph-format.md §2): store plugins with source, version, commit, url and hash; built-in packs as source `builtin`; plain folders as `local`. A plugin that is not installed keeps the entry the document had. `check_plugins` compares by name: a pinned git entry is satisfied only by that commit of that source; `builtin`, `local` and semver-range entries by any installed plugin of the name.
- **Bundles**: `vendor_plugins` adds `plugins/<host>/<path>@<commit>/…` for every pinned git plugin in the store; importing a bundle leaves them beside the document. `sync_plugins` fetches from the repository; only when that cannot be reached and the tree beside the document has the document's `hash` does it ask `install_from_bundle {name, bundle, source}` (`details`: `plugins` as in `install_plugin`, `why`), one question per plugin. `PluginSync.approved`, settings, grants and remembered answers do not count, a headless engine refuses, and then the plugin is in `failed`. `GraphSource::Graph.dir` names the folder; without it an open document with the same id and requirements is looked for.

Every method is required (no default bodies), so an implementation that misses one does not compile. `LocalEngine` implements it in-process and adds synchronous accessors for the UI render path
(`with_session`, `registry()`, `models()`) so drawing never awaits. `IpcEngine` (`graft-ipc`) implements
it over the app socket. The engine owns a tokio multi-thread runtime; the UI bridges events into GPUI
through an `async-channel` drained by a `cx.spawn` task (progress/preview events coalesced to one
repaint per frame).

`EngineEvent`: `doc_changed {doc, revision, origin, label, changes}` (agent edits appear live through
this), `doc_opened`, `doc_closed`, `selection_changed`, `run {RunEvent}`, `models_changed`,
`recipes_changed`, `plugins_changed` (node specs, categories or environments may differ: ask again), `model_download {progress: DownloadProgress {plugin, model, title, state: checking \| downloading \| verifying \| installing \| done \| failed \| cancelled, file?, file_index, files, done_bytes, total_bytes, bytes_per_sec, message?}}` (a resume, a retry or an error in `message`; the app's Models panel and `graft models download` render it), `approval_requested`, `approval_resolved`, `memory {state: MemoryState}` (after every worker report and
worker stop: the status bar's VRAM and RAM and the resident-model card stay live from it), `storage {state: StorageState, removed?: [path]}` (after every job, Clear, change of a limit, pause and resume; `removed`: previews no longer kept), `outputs_marked {paths, mark}` (`mark` null: the mark was taken away). `RunEvent`: `job_queued {job, batch?: {first, index, total}}` (`batch` when one request queued several runs: the first job's id names the batch, `index` counts from 1; the app's Queue groups by it), `job_started`,
`node_state {Queued|Cached|Running|Done|Failed|Cancelled|Skipped}` (constant nodes the compiler folded, `Plan.folded`, are `Done` when the job starts; a node a cancel stopped is `Cancelled`; when a job ends no node is left `Queued` or `Running`: waiting nodes of a succeeded job are `Cached` (what they feed came from the cache), of a failed or cancelled one `Skipped`), `node_progress {step, total, activity}`,
`node_preview {RGB8 ≤ 512 px}`, `node_audio {node, port, sample_rate, channels, pcm}` (a chunk of the sound a node streams while it
runs, `ctx.stream` or `ctx.audio_chunk`: interleaved little-endian f32; the app plays it in the node's media slot or in the output node it feeds until the
file arrives; never dropped), `node_text {node, port, text}` (a piece of the text a node writes while it runs, `ctx.stream`: it adds to what came
before on that port; never dropped; `graft run --json` leaves it out, like `node_audio`), `node_image {node, port, index, RGB8 ≤ 512 px}` (a picture a node finished while it
still runs, `ctx.stream`; `index` counts the pictures of the port, and each takes the place of the one before), `node_warning {node, message}` (a node's `ctx.log.warning`, for the person who runs it: the app marks the node until it
runs again, `graft run` prints it; sent again when the result comes from the cache, from the disk cache of an earlier session too (the entry keeps it); also in `log`), `node_outputs {node, outputs}` (an output node's files, §9), `job_finished
{status, outputs, error}`, `worker_state`, `log`. Delivery: every subscriber has its own unbounded queue, so no
job, node-state, document or approval event is ever dropped; a subscriber more than 8192 events behind misses only
progress (`node_progress`, `node_preview`, `node_image`, `log`, `memory`, download byte counts) until it catches up. `JobSnapshot.info` maps a node path to run info beyond its state (Free VRAM:
freed and remaining VRAM and the models that moved; Unload model: what it unloaded), for the node hover card.
Pickle model files (`.pt`, `.pth`, `.ckpt`, `.bin`) need no approval: nothing is asked for them before the job is
queued and nothing about them travels in `ExecHints`. The nodes read them weights-only.

## 8. Execution

- **Queue.** `Queued → Compiling → Running → Succeeded | Failed | Cancelled`. A job is compiled when it
  comes near the head, with the seed state, model index and input files of that moment: of a batch or open workflow two
  compiled runs wait, and the next is compiled when one of them starts or ends. GPU jobs run one at a time; jobs of only
  Rust nodes run alongside at once: that is known before they are compiled when the check of the run says so
  (`Runtime::enqueue_as` with a `RunOutline`), as are the nodes a waiting run lists as `queued`. Without it the first
  compiled run of a batch tells, and a single run is compiled at once. A fully cached run passes
  the others once it is compiled. A run that is cancelled before it starts gives its increment seeds back: the next one takes
  them, unless a later run that stays has taken the seed after them; when it is queued again with its seeds, no run compiled after
  it gets these. Ended runs: the newest 1000 that ran can be asked for, and as many that never started.
- **Placement and co-location.** All built-in GPU node families (core pack, detect plugin) share the
  `torch` environment group, so a loader → encode → sample → decode → detail chain lands in one worker
  and tensors never leave the GPU (CUDA IPC is never used, on any OS). An edge that would cross
  environments gets an export/import pair through shared memory and a `chain.split` warning.
- **Executor.** Ready set = nodes whose inputs are available (memory cache, then disk cache; a disk hit
  is imported lazily). Rust nodes dispatch on a blocking pool; worker nodes go to their worker's run
  queue. Regions instantiate bodies per element/iteration/branch/attempt. On `Result`: record values,
  cache. Values no cache keeps are `Release`d when the body instance that made them ends (a map
  element, loop iteration, branch or retry attempt), unless they leave it through its outputs; those
  and the root's when the job ends (Runtime details → Caches). On `Failed`: cancel the job's other
  tasks, keep completed results cached so a re-run resumes from the failure point.
- **Run-queue order (model-swap minimisation)**, best first: (1) chain continuation of the task that
  just finished; (2) all required models already resident per the last `ModelState`; (3) same model
  set as the current one; (4) depth-first toward an output; (5) job priority, then FIFO. While a task
  runs, `Prefetch { tier: cpu }` warms the next distinct model set when it fits into the room the `cpu`
  tier has free; a prefetch never evicts, so it cannot push out the set the running task uses. A FLUX → SDXL graph mapped over
  N prompts runs every FLUX element before one swap to SDXL.
- **VRAM policy.** Before a GPU task whose estimate (weights from registry sizes + `vram_hint_mb`)
  exceeds free VRAM, send `TrimVram`. One worker holds the GPU lease at a time. `memory_mode = auto`
  picks `gpu` when the call fits the accelerator memory free now (other programs' use counted), else
  `sequential_offload`; FLUX text encoders with `device = auto` run on the CPU when they do not fit.
  `OutOfMemory` in auto mode is retried once in `sequential_offload`, then fails with a `fix` suggestion.
- **Cancel.** Queued tasks dropped; running worker tasks get `Cancel` (kill after the grace period);
  Rust tasks stop between items. The job ends `Cancelled` only after every task acknowledged or its
  worker was killed. Produced values stay cached.
- **Side-effect nodes** (`effect` in the spec) are never cached, run on every run that was queued (an
  agent's run asks first, see `run` below), and get `idempotency_key = blake3(graph id ‖ node path ‖
  input keys)`; an effects ledger skips keys that already succeeded. Inside regions an effect node runs
  only on final outputs: in a `Retry` body its task is held until that attempt's `accept` resolves and
  runs only for the accepted attempt (or for the returned last attempt with `on_exhausted: last`);
  rejected attempts never run it, and `accept` may not depend on an effect node (`effect.in_accept`). In
  `Map` and `Loop` bodies it runs per element or iteration once that element's other outputs exist. No built-in node is a side-effect
  node; `SaveImage` is an ordinary output.
- **Held runs** (since 0.1.6). `RunRequest.hold {requests, files}` makes a run that leaves out what acts outside Graft: for a test, or a check of
  somebody else's workflow. `requests` holds nodes with an `effect`, and all nodes of a plugin that is not part of Graft when its code shows network
  use, other programs or compiled code, or cannot be looked at. `files` holds output nodes that do not declare `writes: "session"`
  ([plugin-manifest.md §3](plugin-manifest.md)). It is decided before a node starts and before its cached result is looked up, also in the bodies
  of Map, Loop, Retry and If. What a held node reads is still made. The held node and the nodes that need it end `skipped`; `JobSnapshot.held`
  says what was held and why (the run's own targets first, with "This target did not run."), `not_run` what needed it (`needs <node>`), and
  `node_held` comes as an event. Everything else runs and the job succeeds. Such a run sets up no Python environment and downloads nothing:
  what is missing is an error that names it. It asks for no approval of what it holds, uses up no seed, keeps no result in the
  cache, and with `files` the nodes get a folder of the session as their outputs folder and no record or details file is written.
  `check` with the same `hold` says beforehand what would be held, in `path.held`, and what would not run because of it. Running it again holds the same. The worker refuses what
  a node does beyond its declaration ([worker-protocol.md](worker-protocol.md)). This is a guard against accidents and no sandbox: an installed
  plugin runs with your permissions.
- **Determinism.** Seeds are resolved and recorded by the core; noise is drawn on the CPU from an
  explicit generator (worker protocol §Noise), so a seed gives the same composition on any GPU.

Runtime details (`crates/graft-engine`):

- **Evaluation.** Each body instance (the root, a `Map` element, a `Loop` iteration, an `If` branch, a
  `Retry` attempt) evaluates a node the first time something reads it, as its own task; a node starts its
  eager producers together, so independent work meets in the run queue. The cache is consulted before a
  node's inputs are read, so a hit never touches its upstream. Instance nodes are shown as
  `n_map[2]/n_x`, `n_loop[0]/n_x`, `n_retry[1]/n_x`, `n_if/then/n_x`; their run-time keys are
  `element_key(region key, index, node key)` (index: element, iteration, attempt; `If`: 0 then, 1 else).
  An instance runs its outputs and output nodes that involve no side effect first, then side-effect
  nodes and their readers; a `Retry` attempt first evaluates only `accept`.
- **Run queue.** One per worker environment. A task's model set is its resolved model hashes plus the
  descriptor `key` of every model handle on its `resources.models` ports; "resident" means a
  `model_state` entry with exactly that descriptor key in the `gpu` or `cpu` tier ("all resident" looks
  at the descriptor keys only: `model_state` names models by loader key, never by file hash). Each grant is
  logged (`scheduler`, debug) and a change between two non-empty sets is logged as a swap. When a task
  is granted, the next distinct set's descriptors that are not resident are prefetched if their bytes
  (from `model_state`, else the descriptor's `bytes`) fit into the free room of the `cpu` tier:
  `WorkerSettings.ram_budget_bytes` minus the `cpu`-tier entries of the last `model_state`, or the
  worker's free RAM without a budget. Otherwise (or with an unknown size) no prefetch is sent and the
  reason is logged once per set.
  `RuntimeConfig.run_order = Fifo` turns the scoring off (development comparison).
- **Cancel.** Every worker task of a job waits on the job's cancel flag (`Runtime::cancel`, or the first
  failure): a cancel that comes before the task's `Execute` was sent (while it waits in the run queue,
  while its worker starts, while its inputs move) ends it at once without starting it (a worker start
  goes on in the background for the next task, and values already imported for it are released when
  the job ends); one that comes later
  sends `Cancel` once the worker connection has registered the task, so it is never dropped.
- **Jobs.** A job needs the worker slot when it has a worker node, unless every target is a readable
  memory hit. Jobs waiting for the slot keep their queue order, which `Runtime::run_first`
  can still change, and never hold up the jobs behind them: a
  job that needs no slot starts as soon as it is compiled, also while a worker job waits; when a result it counted on has gone since, it
  takes the slot before its first worker task. The steps of the assistant wait for the same slot, behind every job (§8a). A compile error fails the job with kind `invalid_graph` (errors in `detail`).
- **Caches.** Memory: LRU over node entries, bounded by `RuntimeConfig.results` (`ResultLimits {entries, ram, vram,
  keep_free}`; defaults 2048 entries, an eighth of the RAM (1 to 16 GiB), a tenth of the card (at most 2 GiB)). The
  worker reports the storages behind every resident value (`TaskStats.sizes`), so a tensor that several results share
  counts once and a view counts its whole storage; models and other handles count nothing. Every 2 s, and after
  every stored result, the system's available RAM is compared with `keep_free` (default an eighth of the RAM, 1 to
  8 GiB): when there is less, the oldest results go until the difference is made up. Entries a running job has read or
  stored are pinned until it ends. A hit is used only
  while each resident value is held by the live worker or has a descriptor; a value is
  released when neither the cache nor a job holds it. Resident values no cache keeps (keyless nodes, `CacheMode::Off`) are released when the body
  instance that made them ends (every node it evaluated has finished): a `Map` element, a `Loop`
  iteration, an `If` branch, a `Retry` attempt (a rejected one right after its `accept`). Values that
  leave the instance through its outputs or came in through its parameters, the root instance's values
  and those of an instance that failed are released when the job ends. A value a cache holds (stored or
  hit in this job) is never released by the job, also when a keyless node passes it through. Each
  release is logged (`release`, debug). Disk: only `cache: disk` nodes, under `<cache>/<2 hex>/<key>/` (`entry.json` + one safetensors
  file per tensor bundle, written and read in pieces and checked against its SHA-256 on the way), read and written off the engine's
  threads. `CacheMode::Refresh` replaces an entry; else one that is there stays and is not read for that. Room is made before an entry is written: the least recently
  used ones go until it fits under `disk_cache_bytes`; one larger than that is not written. The
  folder is looked through at the start and when its known size passes the limit: `<cache>/stored.log` has the size of every
  entry an engine wrote, a line each, so that engines on one cache know of each other's. What a failed write or an
  engine that was killed left in `<cache>/tmp/` is removed (not that of an engine that still runs). A hit is imported into
  the worker that reads it. A result, in memory or on the disk, that names a file that is gone is no hit: the node runs again.
- **Storage** (`graft_engine::storage`). `StorageLimits {temp, cache, keep_free}`: bytes of the session folder (default
  5 GB), of the disk cache (20 GB) and the free space that stays on the disk (10 GB in the core; 0: not looked at).
  When a job ends, its temporary files that are no output and that no cached result names are deleted, and over
  `temp` the files of the oldest ended jobs go. Every 5 s while a job runs, and before one starts, the free space is
  compared with `keep_free`: below it the oldest previews go, then the oldest entries of the disk cache, and when that is
  not enough the queue pauses. A running job goes on, waiting jobs stay `queued` with their places (`JobSnapshot.paused`
  says why), cancel and reorder work, the assistant's steps run, and the queue goes on by itself once there is room. The
  outputs folder on another disk pauses it below 1 GB, and so does any disk for a headless engine, which still makes room
  at `keep_free`. These files are never deleted: those a running or waiting job reads or shows, those a cached result a
  running job needs names, the latest a node of an open document shows (`JobSpec.doc`), those an open document names, those
  a viewer holds (`hold_files(owner, paths)`), those `outputs` or `job_status` of a finished job named in the last five
  minutes, and those of the job that ended last (also with a limit of 0). Only entries of the engine's own session and
  cache folder are deleted; a link in them is removed, never followed. A preview that went has `OutputRecord.removed` set,
  and every view says "preview no longer kept".
- **Faults** (`graft_engine::fault`). The queue pauses with reason `fault` when a worker does not start (after one more try when files of Graft were
  put back), and when two runs in a row end with the same error that is not about their own values: the same kind, message and node within one batch, or
  the same `worker_crashed`, `dependency` or `protocol` error in any two runs. It pauses only when other runs wait, and they stay `queued`. `fault`
  names the run that failed last, the environment whose worker did not start (`worker`), the cause in plain words and the error.
  `LocalEngine::repair_python(env?)` puts Graft's own files back, loads its plugins again and starts the worker as a trial; `resume_fault()` ends this pause
  and no other.
- **States.** The node that failed is `Failed`; nodes that could not run because of it are `Skipped`;
  a running node of a cancelled job ends `Failed { message: "cancelled" }`.
- **Side effects.** An effect node of a queued job runs (the approval, when one was needed, came before
  queueing). The run-time idempotency key is
  `blake3(plan idempotency key ‖ instance path ‖ input identity)`, the identity being a digest of the
  node type and its inputs' identities, without the fresh nonce a `cache: none` node's run identity
  carries, so the same effect on the same inputs keeps its key in every run. The ledger
  (`RuntimeConfig.ledger_path`, JSON lines) replays a recorded effect's constant outputs instead of
  running it again. Of runs that come to the same key at once one sends; the others wait until it is recorded and take its
  outputs, or send when it failed or was cancelled.
- **Out of memory.** A task's memory mode is its own `memory_mode` input, else the constant
  `memory_mode` of the node feeding it (a loader), else the worker setting; only `auto` is retried. The
  retry sends `hints.oom_retry`; a failure that stands (after the retry, or at once outside `auto`)
  keeps the worker's message,
  sets `ErrorSummary.fix` to the `SetInput` that moves a root node with a `memory_mode` input (the node
  or its producer) one mode down (`auto`/`gpu` → `model_offload` → `sequential_offload`; no fix once
  it is `sequential_offload`), with a `fix:` line naming it in `detail` (a general hint when there is no
  such fix); `Runtime::failure_fix` returns the same transaction.

## 8a. Steps of the assistant (`graft-engine/src/step.rs`, `turns.rs`)

A step is one call of a function in the core pack's worker, outside any graph (worker-protocol.md §2, `call`): the assistant's model reads and
writes in it. `graft_core::StepRunner` is the way in:

```rust
trait StepRunner { fn run_step(&self, req: StepRequest) -> StepRun; }
StepRequest { entry: "module:function", params: {name: JSON}, so_far: {port: text}, vram_bytes }
StepRun     { next().await -> Option<StepEvent>, stop(), stopper() -> StepStop }   // dropping it stops the step
StepEvent   = Waiting | Working | Progress {step, total, activity, message} | Text {port, text}
            | Done {result, stats} | Stopped | Failed {error}                       // one of these three is the last
```

`LocalEngine` implements it. It is not part of `EngineApi`: no agent, no command line and no plugin can start one. `StepRun::scripted()` gives a
run and the `StepWriter` that feeds it, so that the chat can be tested without a model. The loop around the steps is `crates/graft-assistant`; its documentation (`src/lib.rs`) is the contract
for the window.

- **Inputs.** The function gets the context of a node and `params` as keyword arguments. `so_far` is the text the step has written already, by
  port; the function gets it as the argument `so_far`, only when there is any, and writes only what comes after it. `vram_bytes` is what the step needs on
  the card (0: not known).
- **Turns.** A step takes the slot of the jobs with worker nodes, behind every one that waits; several steps go in the order they came. A run asked
  for while a step works has it stopped at its next check (`ctx.check_cancelled()`), and gets the slot. The step sends `Waiting`, waits, and is
  called again with the same `params` and all its text in `so_far`; a load that was given up starts again. The reader sees one text without a gap and
  nothing twice.
- **Between queued jobs.** After each job a waiting step has the slot for up to `RuntimeConfig.step_share` (20 s) before the next job.
- **Stop** (`stop()`, or dropping the run) is the same cancel: it ends in `Stopped` after all text. Continue and Try Again are a new step with the same
  `params` and the text as `so_far`. A worker that does not answer the cancel within 20 s is killed, as after the 5 s of a node: the first step imports its libraries,
  which nothing can interrupt, and the worker holds the results of earlier runs.
- **The card.** Before every GPU task of a run, in any environment, the assistant's model leaves the card if a step was there since
  (`yield_card`). It stays in RAM while a quarter of the machine's RAM, at least 8 GB, stays available beside it, else its file is read again
  for the next step. A run in another worker also counts the models it is about to load, and is looked at before each of its tasks. Before the first
  step after a run, models in other workers leave until `vram_bytes` are free; those in its own worker make room as for any model.
- **Failures.** A crash of the worker ends the step with `Failed {kind: worker_crashed}`; the next step or run starts a new one. Without the Python
  environment a step fails at once with `dependency`; it never builds one.

## 8b. Preparing a workflow (`graft-core/src/prepare/`)

"Install what this workflow needs" is one plan, one question and one card, the same for the window, the assistant and MCP.
All types are serde + JSON schema. Examples of every state: `graft_assistant::fake::prepare`.

`PreparePlan` is the question, in `ApprovalRequest.details["prepare"]` (`PreparePlan::asked(&request)`):

| Part | What it is |
| --- | --- |
| `downloads` | One row per file: `title`, `file`, `left_bytes` (of `bytes`), `source`, `license` (its `note` says what it leaves out), `why` this file, the `inputs` it is for, `others` that would fit. `optional`: the row has a tick (`chosen`). `needs_token`: gated and no token stored |
| `found` | Inputs a file on this PC fits; filled in without a download |
| `unknown` | Models without a declared source, each with a sentence and the files `here` that could stand in |
| `python` | Graft's Python parts, when they are not set up |
| `plugins`, `problems` | Missing or turned-off packs, and what else keeps it from running: named, never changed |
| `download_bytes`, `folder`, `free_bytes` | The total, where it goes and what is free there |
| `blocked` | Why nothing can be downloaded now (disk, offline): a sentence and what helps |

`Preparation` is the card, whole in every `EngineEvent::Preparation`: `state` (downloading, paused, finishing, done,
failed, cancelled), `files` with bytes and state each, `python`, totals, `bytes_per_sec` and `seconds_left` once known,
and at the end `ready` or `problems`. A `PrepareProblem` is a sentence with a `help`: `retry`, `download_folder`,
`network`, `token` (with the page whose terms are accepted; the token goes into Preferences, never into a chat), `setup`.

- **What is missing.** Every model input of every scope: a pattern (`*q4*`), an input nobody set that its node cannot run
  without, the rows of a list value, and a named file that is not here. An installed file that fits comes first. A node that
  is muted, bypassed or never reached makes its row `optional` and unticked.
- **Which file.** The declared models nearest to what the input asks for (the rules that pick among installed files); among
  equals the largest that takes at most three quarters of the card's memory and fits the RAM, else the smallest; a gated one
  without a token last (`graft_registry::Room`). `instead` takes another of the row's `others`. A declared model's `needs`
  come with it. The Models panel and `model.missing` offer the same file.
- **The question** is one approval of kind `download` (with only Python parts: `sync_environment`). The window answers with
  `LocalEngine::answer_preparation(id, skip, instead)`, or `resolve_approval` when nothing was changed; the assistant's talk
  with `answer_list`. Where a rule of Preferences > Agents and Approvals settles `download` without a question, the Python
  parts still ask by their own rule. Headless only the origin `cli` can carry consent.
- **The work** runs in the engine, one file after the other, Python parts last. A file that fails does not stop the others;
  `resume` retries it. Pause and Cancel also stop the Python setup; what uv has downloaded stays in its cache. Work that is
  not over is kept in `<data>/prepare.json` and goes on at the next start of the app (paused stays paused).
- **The end.** The files go into the inputs as one edit with the turn that asked (`turn`), the workflow is checked again, and
  with `then_run` it runs when it is `ready`. A closed document takes the files for its patterns when it is opened again, as after any download. For a graph or a file
  only the models are downloaded.
- **One path for every model file** (since 0.1.5). A single model or a looked-up link is a `Preparation` too, with an empty `graph`:
  `LocalEngine::offer_download(&DownloadRequest) -> PreparePlan` says size, room, licence and whether a token is missing,
  `start_download(DownloadRequest) -> Preparation` begins, `prepare_control` steers, `clear_downloads` empties the list of those that are over.
  `download_models` and the Assistant's model list use it as well. `DownloadRequest.what` is `Declared { plugin, model }` (with what it `needs`,
  unless `only`) or `Link(ResolvedModel)`; requests with the same `line` go one after the other.
  Files are fetched by place on the disk: whoever asks for a file that is on its way joins that transfer, and it stops only when nobody wants it
  any more. A file moves to its name after its size and, where the source has one, its SHA-256 were checked.
  A lost connection is tried six times, counted anew after each new megabyte. What is here already is read once (the row says
  "Checking what is here"; Pause and Cancel end that too) and needs no free space again.
  `download_room() -> DownloadRoom` has the free space, the reserve and what running downloads still need.
  New fields: `card`, `ended_ms`, `stopping` (the file is being let go of) and `removed_bytes` (what Cancel deleted).

## 9. Outputs

`OutputRecord { job, node, port, index, path, mime, bytes, width?, height?, duration_ms?, kind:
saved|preview, manifest, meta, text? }`; `text` is the content of a `text/plain` output up to 64 KiB (Preview
Text), so the CLI and agents read text results without the file. `mime` is the concrete type: a worker's `FileValue.meta.mime` wins over
the declared pattern (`File<video/*>` → `video/mp4`), then a concrete declared type (a Rust node's file
takes its port's mime), then the type the file's extension names inside the declared family (png,
jpg/jpeg, webp, gif, mp4, webm, wav, flac, mp3: `File<image/*>` + `.png` → `image/png`), else
`application/octet-stream`; `width`,
`height` and `duration_ms` come from the file metadata (PNG dimensions are read when it has none), and
`meta` is the whole metadata object (`null` when none; control-media.md §5.1). When an output node
finishes, cache hits included, `node_outputs {job, node, outputs}` announces its records before
`job_finished`, so inline previews update at once. Saved outputs go to the configured outputs directory; previews to the
job's folder in the session folder, `<data>/tmp/session-<pid>/<job>/` (worker `temp_path` files too), which
`Runtime::shutdown` removes, the oldest earlier (§8 Storage); a session folder whose engine ended without shutting down (its `.lock` is free)
is removed by the next start. Manifest and PNG embedding: [graph-format.md §5](graph-format.md).

A job keeps the outputs folder it started with (its project's, else `outputs_folder()`, which
`set_outputs_folder` changes while the engine runs). An output node with a `folder` input of widget `folder` saves
there instead: a relative folder is inside the job's, quotes are dropped, a missing folder is made, and one that
cannot be written to fails the node (`invalid_input`) with its path. Those folders are kept in
`<data>/ui/output-folders.json` for the Outputs panel.

Every `File` value of an output node (also inside lists) is an output record. Output nodes whose id
starts with `Preview` get the job's session folder as their sink. A keyless output node (a Save) whose
inputs have the same identities as an earlier run and were made by the same code with the same model files (`PlanNode.hash`, in a
region also `Region.sources`), writing into the same folder, reuses that run's
files while they exist: it reports `Cached` and writes no copy (`<cache>/saved-outputs.jsonl`; `cache:
refresh` or `off` writes again, and the files of a `refresh` are those later runs reuse). When the job ends, every fresh PNG output
gets the finished manifest (outputs, timings, cache counts) and the graph as its `graft.manifest` /
`graft.graph` chunks (pixels unchanged), replacing the provisional manifest `SaveImage` wrote while the
job ran; a file cannot carry its own hash, so that embedded copy lists fresh PNG outputs with an empty
`sha256`. Then the manifest with every output hash (taken after embedding) goes into the records, and beside each fresh output when
`[outputs] details_file` is on (`<file>.graft-manifest.json`; previews have it in the session folder always). A cached output keeps
its earlier file and manifest.

**Records** (`graft_engine::records`, `Runtime::records`): `<data>/output-records/runs/<job>.json.gz` holds the manifest of a run
once; `files.jsonl` says which file came from which run, with size, time and sha256, one line per change, and is rewritten when most
of it is history; `open/<job>.json` are the newest manifests as plain JSON (at most 200 and 64 MB), which `OutputRecord.manifest`
names (`records::present` writes one again that had to go). `records::details(records, file)` is the one reader: the manifest
beside the file, else the record, else the PNG. The record holds for the file, not its name: one with the size and time of its entry is
taken as it is, any other is compared by sha256 (so call it off the UI thread), which finds files moved or renamed outside Graft and
refuses one another program put in the place. `Records::sent` takes the record along when Graft moves or copies a file. A clean-up a
minute after the start and every 12 hours forgets files that are gone for 30 days and the runs none of whose files is left; a file whose
disk is not connected is not gone. `LocalEngine::{old_details, tidy_details}` take manifests beside outputs in and hand them to the
trash, for Preferences; `details_files` (`EngineApi`, IPC minor 3) reads and sets the switch.

 `png_meta::{read_text_chunks, graph_from_png, manifest_from_png}` read
them back.

## 10. The in-process facade (`LocalEngine`)

Code: `crates/graft-core/src/local/`. Transcripts: `cargo run -p graft-core --example drive`.

- **Start.** `LocalEngine::start(config, headless)` builds the node registry (`graft.std`, `graft.flow`
  and the plugin roots: `Config::plugin_roots()` = the configured `plugin_dirs` / `GRAFT_PLUGIN_DIRS`, else `python/plugins` of the Python root (`graft_workers::find_python_root`: `GRAFT_PYTHON_ROOT`, else `python` beside the executable, `../share/graft/python`, `python` in a folder above the executable, then the checkout it was built from while it exists; `Config::missing_packs()` names the folders searched when nothing is found, as an error diagnostic in the registry), then the user's folder `<data>/plugins` when it exists), the model registry (index in
  `<data>/model-index.json`; a headless start scans before it returns, the app scans in the background; both watch the folders, also one that appears later (within 30 s); `scan_models()` awaits a scan), the worker
  pool (idle timeout, memory mode, device index and the RAM / VRAM budgets from `[workers]`) and the runtime,
  and loads the JSON seed store `<data>/seed-state.json`. It owns a multi-thread tokio runtime, so it can be
  started inside or outside another runtime; `shutdown()` writes a last recovery pass and stops the workers.
- **Configuration.** Layers merge key by key (tables recursively, other values replaced): built-in
  defaults → user `config.toml` → development file (`GRAFT_DEV_CONFIG`, else `.graft-dev/config.toml`) →
  `GRAFT_DATA_DIR`, `GRAFT_OUTPUT_DIR`, `GRAFT_UV`, `GRAFT_PLUGIN_DIRS`, `GRAFT_MODEL_DIRS` (the list
  replaces the roots; a root the files already name keeps its layout). A file that does not parse is an
  error. An outputs or download folder that cannot be opened is not: Graft's own folder is used and
  `folder_problems()` says why. Extra keys: `[workers] ram_budget_mb / vram_budget_mb` (RAM: 60 % of the machine's when not set, 0 = no cap),
  `[cache] disk_gb / memory_entries / memory_mb / memory_vram_mb / memory_keep_free_mb` (not set: the defaults of §8),
  `[storage] temp_gb` (5) `/ keep_free_gb` (10) (10^9 bytes, as `disk_gb`; fractions allowed; §8 Storage),
  `[outputs] details_file` (default `false`; graph-format.md §5),
  `[recovery] interval_secs`, `[media] ffmpeg / ffprobe` (optional paths: the app reads them, workers get
  them as `GRAFT_FFMPEG` / `GRAFT_FFPROBE`, falling back to the host's own variables), `[approvals]
  install_plugin / download / sync_environment / agent_actions` (`"ask"`, the default, or `"allow"`; the rows of
  Preferences > Agents and Approvals) and `[agents] allow_attach` (default `true`; the switch in Preferences > Agents and Approvals),
  `[assistant] model` (an id of `crates/graft-assistant/src/models/models.toml`) or `file` (a model file of the user's own, wins over `model`; neither:
  the one recommended for the card), `agent` (`"claude"` or `"codex"`: the user's own program answers instead, wins over both;
  [outside-agents.md](../outside-agents.md); another value is as if it were not there) and `enabled` (default `true`; `false`: no button, no panel, no entry points).
- **Documents.** One `Session` per open document behind a lock; `edit_graph` is the only write path and sends
  `doc_changed` (origin and label of the transaction; undo and redo carry origin `undo` / `redo`, and a
  no-op sends nothing). `set_selection` sends `selection_changed`. Opening a path that is already open
  returns the open document; a PNG's graph opens as a copy under a new id. `with_session` gives the UI
  synchronous access. Several documents stay open at once (`list_documents` marks the active one); each has
  its own session, revision and undo history. `save` first collects input files (portable inputs); `validate`
  adds `file.missing` / `file.hash_changed` and the run's compile (§4); `locate_input`, `export_bundle` and
  `import_bundle` are the facade's names for the Locate and bundle methods.
- **Runs.** `run` resolves the source (open document, inline graph or recipe), compiles once to refuse a bad
  graph before queueing (`CoreError::Invalid` with the compile diagnostics), asks for the approvals the plan
  needs, then queues `count` jobs; each job compiles again near the head of the queue (every run uses
  `run_index` 0: the engine commits a job's increment seeds when it has compiled it, so the next job already
  starts one past them). Approvals asked before queueing: `side_effect` per effect node that requires approval
  when the run's origin is neither `ui` nor `cli` (an agent's run: the "Agent actions" row of Preferences >
  Agents and Approvals) and `sync_environment` per
  environment that is not ready (an approval lets that environment's next build download;
  a disabled environment is refused with the way out). Model files, pickle formats included, need no approval. A denial is `CoreError::Denied` with the explanation.
- **Approvals.** Two kinds are for the user alone: `agent_tool {agent, wants, detail}` (a program of another vendor in the assistant's
  chat wants to use a tool of its own) is asked every time, `agent_account {agent, notice}` (where the messages go) once, and every yes to it is
  remembered. No `[approvals]` row, no grant and, for the first, no remembered answer decides them; a headless engine denies them.
  `asset_read {agent, goes_to?, name?, files?}` (a program whose answers leave Graft wants to read of the assets) is never remembered; in the assistant's chat the user
  alone answers it, for an MCP client the `agent_actions` row counts too. `asset_change {action, name, asset, files?}` is asked before an agent deletes
  an asset or removes or replaces its files ([mcp-cli.md](mcp-cli.md), Assets).
  `file_use {agent, goes_to?, file}` (since 0.1.7) is asked before a program of another vendor in the assistant's chat brings a file or folder into the
  workflow (`LocalEngine::brought_in`): by the user alone, never remembered; a yes holds for the chat. `side_effect {node, effect, sites?, files?, at_run?}`:
  the last three since 0.1.7; a remembered yes covers the same sites and files only, and `at_run` (only the run knows an address) is never remembered.
  `install_from_bundle {name, bundle, source}` (since 0.1.7) is asked when a plugin's repository cannot be reached and the workflow's bundle has a copy of
  its code (§7a): by the user alone, every time, never remembered.
  `rename_file {from, to}` is asked before an agent's `tidy_workflow` renames a saved workflow's file.
  `trash_models {title, bytes}` is asked before an agent moves models to the trash, every time: a yes is never remembered. All others in this
  order: remembered (`<data>/approvals.json`, read on every check, written only by
  `resolve_approval` with "remember") → the `[approvals]` row that decides the request set to `allow` (an
  MCP-origin request follows `agent_actions` alone, whatever its kind) → headless: the grants of the requesting run, valid only when run and
  request have origin `cli` → denied with an explanation naming the way to approve; the app engine queues the
  request (`pending_approvals`, `resolve_approval`) and sends `approval_requested` / `approval_resolved`
  (the headless engine sends them too, for the MCP approval list). `request_approval_with` takes the run's
  consent explicitly; the trait method finds it through `details.job`.
- **Recovery.** Documents with unsaved changes are written to `<data>/recovery/<doc>.recovery.json` every
  `interval_secs` and at shutdown, and removed on save or close. `forget_recovery` says that the state a document has
  now needs no copy (the window saved it, or the user chose Discard); `release_document` closes a document whose window goes
  and keeps what nobody gave up. A pass that cannot write a copy is said once through `recovery_trouble()` (the window shows it), and again only after a pass that wrote all. When `release_document` cannot write the copy it puts it beside the workflow, as `.<file name>.graft-recovery` with a hash keyed by `<data>/recovery.key`; with no file to put it beside, or when that fails too, the document stays open and the call fails. `list_recovery` also looks beside the recent workflows and those of the last tabs, takes only what this PC wrote, and moves it into the folder. At a start the app calls `tidy_recovery` once, then opens all that `list_recovery`
  finds with `restore_recovery`: the same document id, unsaved, with its path. When the file at that path was saved later, the
  document opens as "<title> (recovered)" without a path and the file stays as it is.
- **Recipes.** `<recipes_dir>` (default `<data>/recipes`) is watched; `list_recipes` returns the graphs with
  `meta.recipe.publish`; a change sends `recipes_changed`.
- **Failures.** `ErrorSummary.fix` carries the one-click transaction; `apply_failure_fix(job, doc, origin)`
  applies it to an open document as an edit.
- **Credentials.** `CredentialStore` (`LocalEngine::credentials()`) stores, reads and deletes secrets in the OS
  keychain (Secret Service on Linux); a missing service is `CredentialError::Unavailable` naming what to start.
  Documents, config, logs and events never hold a secret.

### Workflows from elsewhere (since 0.1.7)

`PublishTrust` keeps by document id what was made here and what came from elsewhere, in `<data>/publish-trust.json`; every field
is optional, and a file of 0.1.x is read. The engine sets the mark wherever it opens a file: `open_document` with `path` or
`png`, `import_workflow`, a `GraphSource::Graph` with `dir`, and `LocalEngine::is_file_of` and `arrived_from` for the window.
A document handed over as JSON gets no mark. Copies take the mark of what they are made of; `save_document` and a run make a
document without a mark one's own and never change a mark. The first start after 0.1.6 takes the recent workflows, and beside the start
the workflows of Graft's earlier runs (`output-records`, details files beside outputs, `runs-again`, counted seeds), as made here, but
for those that were marked. What is opened before that is read counts as from elsewhere until then.

| | |
|---|---|
| `to_ask(doc, plain)`, `allow(doc, plain)` | the sites the question before a run names (none: no question), and the yes to them. For one made here: the sites that were not in it at its last save or run |
| `LocalEngine::files_sent(graph)` | the files and folders that go to those sites or that something is made of |
| `graft_types::Reach` | what one from elsewhere may read: its folder and what was chosen for it, links followed. A path that is outside by its text is never looked at on the disk. `InputDir::reading`, `BankSource::reading` and `Plan::reads` carry it to the compile and the run, where each node's inputs are judged again. `allows` also judges the files named in a material, glTF, GLB, OBJ or MTL file (`named_outside`) |
| `Session::reads`, `to_show` | the same for what a card shows |

A file is chosen by `locate_file` (also for an input that takes a folder) or by an edit of the origins `ui`, `mcp` and `cli` that sets a
value the document did not hold; a paste chooses nothing. A material or 3D file that was chosen is read with all it names. A run of origin `cli` with a graph reads everything.

## 11. Assets (provisional)

Code: `crates/graft-types/src/asset.rs` (shapes), `asset_names.rs` (names), `crates/graft-assets` (the library),
`crates/graft-core/src/assets.rs` (`engine.assets()`, trait `AssetsExt`). New in 0.1.5 and provisional: it may change in 0.1.x.

An asset is a name with one or more files (a character with a face, a side view and a voice; a place; a song; a text) in the
user's own library. A workflow holds it by identity, version and content (`AssetBinding`), never by name alone.

**Calls** (`engine.assets()`; over the app IPC they are the one call `asset_call`, since protocol 1.2):

| Method | Notes |
|---|---|
| `list(AssetQuery) -> AssetList` | words that must all be found (name, tags, labels, called, description), type, tag, kind of file it holds, Deleted; sort by last used, name or made; a page of it. `counts` are of the whole library: per type, per tag, deleted, bytes. `damaged`: item files that cannot be read |
| `get(id)`, `find(name)`, `names()` | with every version; by name in any case; all names with their labels |
| `free_name(name)` | the name, or `name_2`, `name_3`, … |
| `add(NewAsset)`, `edit(id, rev, AssetEdit)` | one Save: whatever it changes, it makes at most one version, and only when files, labels, order, "called", description, transcripts or LoRAs differ. `rev` is the revision the user saw; a newer one is `AssetError::Outdated` and nothing is written |
| `tag(ids, add, remove)`, `duplicate(id)`, `delete(ids)`, `restore(ids)`, `remove_versions(id, rev, versions)` | deleted assets wait 30 days; the current version is never removed |
| `undo(Vec<AssetUndo>)` | every change answers with its `undo`. It is taken back as long as the asset is still as the change left it (else `Outdated`); it is a new revision, and no version is lost or changes its number. Several changes of one asset in one call go back in one step, when nothing else changed it between them |
| `files(id, version?) -> Vec<AssetFileState>` | where each file is: `ready`, `gone`, or `changed` (a linked file with other content). `find_file(id, sha256, path)` points to a file that was moved |
| `thumb(id, sha256) -> AssetThumb` | a picture of at most 512 px, the 256 values of a waveform, or the first lines |
| `used(ids)`, `used_by(id) -> Vec<AssetUse>` | the last use; open and saved workflows that use it, with the version |
| `export(ids, target, all_versions)`, `export_bytes`, `import_plan(file)`, `import(file, choices)` | `<name>.assets.zip`; a Character card can be imported too |

Errors are `CoreError::Asset { problem: AssetError }` with a `code`. A refused call changed nothing.
`EngineEvent::AssetsChanged { ids }` follows every change, also one another Graft made on the same folder; an empty list means: read all again.

**On the disk** (`<data>/assets`; every path inside is relative, so the data folder can be moved):

```
items/<id>.json          one asset with all its versions
files/<16 hex>/<name>    the copies, named by content like `inputs/` beside a workflow; never changed
before/<id>/<rev>.json   the last 20 states, for Undo
deleted/<id>.json        deleted assets
lock                     held for the moment of a write
<data>/cache/asset-thumbs/, asset-uses.json    small pictures and the scan of saved workflows; can be made again
```

- **What cannot happen.** A file is copied under a temporary name, synced and renamed; then the item is written the same way. A crash
  or a full disk leaves the state before or the state after a change, and at most a copy nothing names. Every write takes the lock all
  Grafts on the folder share, reads the item again and compares `rev`.
- **What goes by itself**, once after a start: assets deleted 30 days ago, states for Undo as old, copies older than a day that no item, version, deleted
  asset or state for Undo names. As long as one item cannot be read, no copy is removed, because nobody knows what it names. Clearing the
  cache never touches `<data>/assets`. So the room of a removed version is free 30 days later; `counts.bytes` leaves it out at once.
- **A damaged item**, or one a newer Graft wrote, is listed in `damaged`, left as it is and never written over. Unknown fields are kept.
- **Links.** `FileSource::Path { link: true }` (offered from `LINK_FROM_BYTES`, 500 MB) leaves the file where it is and keeps its size, time and
  SHA-256. With another size or time it is hashed again; other content is `changed`. A linked file is only ever read.
- **Room.** Before files are copied, the free space Graft leaves (`[storage] keep_free_gb`, 10 GB) must still be there afterwards, else `no_room` says how much is
  needed. Words, tags, links and deleting go on without it.
- **Kinds of file** come from the content: picture, video, sound, text (UTF-8, at most 1 MB), other (an SVG too: it has a node of its own).

**`.assets.zip`**: `assets.json` (`{format: "graft.assets", version: 1, assets}`) and `files/<16 hex>/<name>`. Links are copied in and nothing says where a file
was. An import checks the whole archive before it writes (at most 100,000 entries and 64 GiB, portable names, nothing but these two places, sizes),
gives every file its place by its own hash and reads from the file what it is; links in the list are dropped. An asset the library has already
(same id) gets the versions it does not have; none of its own goes or changes its number, and a newer one that came in becomes the current one.

**A LoRA** (`AssetVersion.loras`) is pointed to by SHA-256, name, family, strength and trigger words. The file stays in the Model library and is never
exported. `LocalEngine::asset_lora(name)` gives an installed one in this shape.

**For the compiler and for binding** (`LocalEngine::asset_library()`, no waiting once it is loaded): `known_names()` for `find_names`, `bind(name)` (the
name as the library has it and the `AssetBinding` for the workflow's table), `get(id)` with every version, `file_state(&file)` for its path, and
`known_hash(path)`, the SHA-256 of a copy without reading it.

**In a run.** `compile_with(doc, specs, options, &dyn AssetSource)` gives the plan and an `AssetReport`; `compile` is the same without a library.
What it adds are ordinary nodes beside the encoder (`n_pos/asset_1`): loaders, the reference nodes the encoder declares ([plugin-manifest.md
§3.2](plugin-manifest.md)), VAE Encode and Load LoRA. The plan and its keys are those of the same graph wired by hand, so a renamed asset or a changed tag
runs nothing again, and a workflow without the `assets` table compiles as it always did (`crates/graft-compile/tests/same_plans.rs` runs every shipped workflow).

- **Which files.** Wired references first, then files named one by one (`@mira.face`), then one of each whole asset in turn, up to the model's limit. One that is
  wired or named already is not sent twice. The numbers follow the wired ones in the order of the first mention, and a video's own sound takes the number before it.
- **Which words.** At the first mention "the woman from Picture 1", later "the woman"; with several files on a model that has subjects, one sentence before the prompt says
  which they are and the name becomes `<Subject 1>`. Between double quotes a name is spoken text: "Mira". A text asset is its text, for every model. A model
  that reads words only gets the description; without one the run stops.
- **Where names count.** After wildcards, templates and other text nodes are worked out, so only the name that is drawn is sent. Brackets, colons and bars of a description are
  escaped inside a weight or a schedule. A text written during the run is not searched.
- **LoRAs** of an asset go on the sampler's model path once, with their words at the first mention, when the family fits. One that is loaded there already counts with its own strength.
- **Notes.** Nothing is left out in silence. Each note is in the report and in the plan's diagnostics:

| Code | When |
|---|---|
| `asset.missing` | it is not on this computer and the workflow does not bring it (stops) |
| `asset.file_gone`, `asset.changed` | a linked file is not where it was, or has other content; an Asset node asks for a file the asset does not have (stops) |
| `asset.no_references` | the model reads words only or takes none of the files: the description is used, or the run stops |
| `asset.too_many` | some files have no room; the run stops when a wired or singly named file or a whole asset has none |
| `asset.kind_left_out` | a voice for a picture model |
| `asset.lora` | a LoRA is not used: another family, a missing file, a path that cannot be followed |
| `asset.sound_unknown` | sounds cannot be numbered, because nobody can tell whether a wired video has one (stops) |
| `asset.unbound` | a bank wrote a name the library knows and the workflow does not |
| `asset.written_in_run` | a name was written during the run and stays text; a `NodeWarning` of the node that reads it, without the code |

**`asset_report(RunRequest)`** (also over the app IPC) says all of this without queueing anything, and also when the run would be refused. `AssetReport { prompts, nodes }`: for each
prompt the node and input, where the text was written, `text` with the wildcards drawn and `sent`, what the model gets; its `names` (which version, what stands for it: `files`,
`description`, `text`, `name` or `nothing`, each file with `sent_as`, its LoRAs, `newer`, `now_called`, `from_workflow`, `one_of` for a wildcard's choice, `whole_run` for one in a schedule whose files hold for the whole run, notes) and its numbered
`references`, those that are wired included, with the `model` that takes them, what it `takes` of each kind and `takes_in_all`
(empty: it reads words only); and each Asset node. A random seed draws anew for each report and for the run.

**The run manifest** has `assets: [{name, id, version, files: [{label, kind, sha256, sent_as}], loras}]` for those that were used and `prompts: [{node, port, text}]` with the texts as
sent. Its `graph`, and the one in a PNG, keep "@mira" and the table, so Restore Graph brings back a workflow that works. The last use of an asset is written down when
a run starts, at most once a minute.

**Names** (`graft_types::asset_names`, the one set of rules for everybody). 1 to 40 letters and digits of any language and `_`;
composed (NFC), compared without case, unique in the library (deleted ones not counted); a label is unique in its asset.
`find_names(text, &KnownNames)` gives every mention of a known name: `@mira`, `@mira.face`, `\@mira` (plain on purpose), with the
bytes it takes and whether it stands between double quotes. An @ after a letter, a digit, `.`, `+` or `_` starts no name
(`ann@example.com`), except after a letter of a writing without spaces. In such writing, and before Korean particles, the longest
known name counts. A word that is no known name is text.

## 12. Large workflows, results, runs and workflows beside each other (since 0.1.6)

Types are in `graft_core` (`api.rs`, `results.rs`, `runs.rs`, `tabs.rs`, `numbers.rs`, `import.rs`) and `graft_graph`; over IPC they are protocol 1.3,
and an older side is told to restart instead of losing a part without a word. The MCP tools that use them are in [mcp-cli.md](mcp-cli.md).

**Held runs** are in §8. In `held` and `not_run` a member of a held Map has its own name, and a node of a Loop that was held after the first rounds
stands in both lists. A workflow given by `path` (`GraphSource` with its folder, `dir`) finds the files beside it, and a run of it saves where the opened
one would.

**Problems and parts.**

- `check(CheckRequest) -> CheckReport`: the problems of a workflow up to a `CheckLevel` (`structural`, `semantic`, `execution`, `resource`), each with an id
  that stays across unrelated edits, a rename and a reopen; `summary` groups equal ones; from `execution` on, and with `targets` or `hold`, `path`
  says what runs, what is held or skipped and why, and `unproven` what only a run can show. It runs nothing.
- `read_graph`, `describe_subgraph`: a part of a document; `changes_since(doc, revision)`: revisions go on counting when a document is opened again within one run of the
  app, and a revision from before that is `too_old`.
- `preview_edit` answers as `edit_graph` would and changes nothing. Every `Applied` has an `edit` id; `edit_changes` tells what it changed;
  `undo_edit` takes that one edit back as a new step, also after later ones, and keeps what was changed since (`Kept`); with the `turn` of an
  assistant's turn the step joins that turn's one undo.
- The ops `copy_subgraph` and `change_sockets` give one call a definition of its own and change the sockets of a subgraph; each is one undo step.

**Model files.** `find_models(ModelFind)` can rescan the folders, says how well each file fits a name, and for one left file its trigger words and
defaults. `import_model(ImportModel)` looks at a file by its header (a pickle file is never unpickled) and with `start` asks the user and copies,
moves or links it into a model folder without overwriting anything.

**Results.** `find_results(ResultFind)` takes names (`ResultRef`: `output:n`, job, node, port, a saved path, at most 9) and gives the output with
the facts from the record of its run, with the edits that give the workflow the values and seeds of that run (`take_over`) and what no edit can give
(`not_taken`). A run without a result is refused with how it stands. No other file can be reached, and the answer for a path Graft does not know is the same whether the file is there.

**Runs.**

- `RunRequest.values` (`ValueSets`: up to 64 sets of `node:port` values, `SetSeed` same or each) queues one run per set into the run's own copy of the
  graph; all are checked before the first is queued. `targets` may name `node:port` (up to 9), which adds a preview to that copy.
- `list_runs`, `control_runs(RunsControl { action: retry | first | cancel, … })` and `run_log` see and steer the runs of this session. A call of an agent
  that would cancel or overtake runs of the user asks first; everybody but an MCP client and the Assistant counts as the user.
- A log is kept for the 50 newest runs (warnings and the last 200 lines); home folder and things that look like keys are blanked.

**Memory.** `memory(MemoryAsk)`: card, RAM, disks, loaded models and kept results, and `free` (names, `all`, `results`). What runs now is never touched.

**Workflows beside each other.** `open_workflow` also takes a ComfyUI file, read by the app's importer (refused without a window); `copy_document` opens
an unsaved copy with files named in full; `compare_document` with another document, a file or the saved file; `list_workflows`; `put_away` closes a
document and keeps its unsaved changes for the next start.

**Questions** (approval kinds): `import_model`, `runs {action: start | cancel | first | free_memory}`, `result_read`. Only the user's own answer grants them,
except `start` (the Assistant above 8 runs in one call), which "Agent actions" can allow. None is remembered.


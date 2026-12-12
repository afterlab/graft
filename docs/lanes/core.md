# Lane core — notes

Owned by the core lane (see [PLAN.md](../PLAN.md) §3). Each package agent appends one section:
package id, what was built, evidence paths under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations from
the contracts, the inbox requests it handled or rejected (and why), open items. Requests to other lanes
are not written here: they go to the owning lane's inbox, `$LEAXER_INBOX/<owning lane>.md`.

## K1 — types and documents (2026-12-12)

**Built**

- `leaxer-types`: `assign.rs` (`assignable` with ancestor-chain arch binding, coercions, implicit-map
  detection, bounded whole-type variables, `substitute`, `Connectable` + `connectable` + `rank`,
  `Bindings::for_spec`); `arch.rs` (`ArchRegistry`: registration from manifests parents-first,
  duplicate / parent / id checks, ancestors, children, inherited latent, titles); `typing.rs`
  (`type_node`: per-instance typing with bind-rule presets, spec-order binding plus a second pass
  against the final bindings, mapped outputs as `List<…>`; `NodeSpec::input_port` for variadic
  `name.N`); `ids.rs` id rules (`NodeId::is_valid`, `$in`, `PortName::base`/`variadic_index`,
  `is_prefixed_id`); `types.rs` helpers (`ArchId::parent`/`depth`/`is_valid`/`more_specific`,
  `Type::arch_parts`, `is_constant_capable`).
- `leaxer-graph/src/doc.rs`: `GraphDoc::new` (UUIDv7), `load` (format tag and version checked,
  `DocError`), `with_new_id`, scope helpers (`scopes`, `has_scope`, `scope_nodes(_mut)`,
  `node(_mut)`, `scope_layout(_mut)`, `links`, `consumers`, `subgraph_calls`, `Scope::layout_key`),
  id generation (`fresh_node_id(_with)`, `fresh_reroute_id`, `fresh_frame_id`, `fresh_subgraph_id`,
  `fresh_id` with injectable entropy); defaulted fields are skipped on save.
- `leaxer-compile/src/key.rs`: `canonical` (hand-written canonical msgpack: NFC keys sorted by
  bytes, smallest widths, unsigned family for non-negative ints, f64 floats, NFC strings) and
  `canonical_const`.
- Examples: `leaxer-types/examples/types_demo.rs`, `leaxer-graph/examples/doc_roundtrip.rs`,
  `leaxer-compile/examples/canonical_demo.rs`. Schemas regenerated (`cargo xtask schema core`).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K1/`)

- `types_demo.txt` — arch registry from the committed core manifest (8 archs, chains, inherited
  latents, refused registrations); assignability table (sdxl↔flux1 refused, flux1.dev → flux1 exact,
  flux1 → flux1.dev refused, Int→Float, Seed↔Int, mime patterns, List→T maps, `List<Int>` → `Float`
  refused, `Bool`/`Image` into `Compare`'s `T` refused by its bound); one-variable chains in any
  order; node typing (LoRA on FLUX dev → `Model<flux1.dev>`/`Clip<flux1.dev>`, its clip into
  TextEncodeFlux, EmptyLatent bind rule, FLUX/SDXL and schnell/dev refusals, mapped sampler and
  Compare with `List<…>` outputs, Int+Float widening, variadic MakeList); snap ranking; substitute.
- `doc_roundtrip.txt` — both contract examples (incl. embedded and referenced `banks`) load → save
  with no semantic diff and a byte-identical second save; new document, generated ids, id rules,
  consumers, unknown top-level and node fields preserved, wrong format / newer version refused.
- `canonical_demo.txt` — integer widths at every boundary, f64 floats, NFC (composed = decomposed),
  str/map/array header widths, key-order independence, typed constants; every encoding decoded by
  rmp-serde back to the same value.

**Deviations from the contracts** (contract text updated in the same commits)

- `Connectable` moved from `leaxer-graph/src/session.rs` to `leaxer-types` (next to `assignable`);
  session.rs re-exports it (two-line change outside `doc.rs`, inside the lane).
- `Bindings` gained `arch_bounds` (bounds from `TypeParamKind::Arch`).
- types.md §3: a list maps into a non-list port only when its element fits exactly (no coercion inside
  a mapped element); an unbounded variable takes a list whole; `Float` meeting `T = Int` widens to
  `Float`; a bounded variable accepts a type that coerces into a member (`Seed` → `Int`); arch
  conflicts are `Mismatch::Arch`.
- types.md §2: `ArchRegistry` requires a declared parent to equal the dotted prefix.
- graph-format.md §2: generated-id alphabet, `load` checks, saves omit defaults (the generated graph
  schema loses its `default` annotations; fields stay optional).
- core-api.md §6: canonical encoding details.
- New dependency `unicode-normalization` in `leaxer-compile` (already in the lockfile transitively;
  Cargo.lock gains one line).

**Inbox**: no requests were open for the core lane.

**Open items for later packages**

- K2: `Session::port_types` / `can_connect` / validation should call `type_node` and `connectable`
  (the bind-rule presets come from constants and `ModelTypes::arch_of`).
- K3: back `SpecSource::arch_parent` and plugin diagnostics with `ArchRegistry::from_manifests`.
- K4: interpret constants against the port type, then hash `canonical_const`.

## K2 — sessions and edits (2026-12-12)

**Built** (`leaxer-graph`, plus two variants in `leaxer-types`)

- `session.rs` / `apply/`: `Session::new` (declarative migrations, initial validation, `LoadReport`), `apply`
  (atomic on a working copy, `StaleRevision`, no-op transactions neither bump the revision nor enter
  history), `undo`/`redo` (inverse applied as a new revision, selection restored), `select`, `copy`,
  `validate`, `port_types`, `can_connect`. Every `EditOp` returns its own inverse: simple ops invert to
  the opposite op, structural ops (remove, insert on link, version change, variadic removal, reroute
  removal, group/ungroup, subgraph interface/removal, paste, interface unexpose) invert to a `restore`
  snapshot of the scopes they touched. Generated ids (nodes, reroutes, frames, subgraphs, call nodes,
  paste and expand remaps) are written back into the stored transaction so redo replays the same ids.
- `history.rs`: bounded stacks (500), coalescing by `CoalesceKey` (a repeated `set_input` replaces the
  value; other ops append, the inverse undoes all). `selection.rs`: `Item`, `SelectOp`, prune on every
  document change.
- `typer.rs`: one typing path over `type_node`/`connectable` for `port_types`, `can_connect`, `Connect`,
  validation and change sets (bind rules from constants and `ModelTypes::arch_of`, subgraph calls typed
  from their interface). `constant.rs`: constants checked against port type, range, choices, colour.
- `validate.rs`: `type.mismatch`, `type.arch`, `type.unbound`, `input.required`, `input.range` (clamp `fix`),
  `input.choice`, `model.missing|hash_changed|unsupported`, `node.unknown`, `node.deprecated`,
  `port.unknown`, `graph.cycle` (scope and subgraph calls), `flow.interface`, `interface.bind`,
  `interface.type`, `effect.in_accept`, `migration.applied`; `Applied.diagnostics` carries the problems an
  edit introduced. `changes.rs`: `ChangeSet` computed by diffing before/after (including re-typed nodes).
- `migrate.rs`: the five declarative ops plus `retype`, run on load and by `change_node_version`.
- `fragment.rs` + `apply/paste.rs`: copy (internal links, routes, called subgraphs and their layout) and
  paste (collision remaps, outside links dropped, coordinates moved to `at`). `apply/group.rs`:
  collapse (typed interface from the boundary links, call node at the centroid) and expand.
- Contract changes (same commits as the code, schema regenerated): new ops `set_requires`, `set_bank`,
  `restore`; `paste.at` optional; `set_node_layout.layout` optional; `collapse_to_subgraph.call` and
  `expand_subgraph_call.ids`; `EditError::InterfaceType`; `SpecSource::versions` and
  `ModelTypes::status` (defaulted); `Fragment.subgraph_layouts`; `Mismatch::Cycle`/`Port`; diagnostic
  code `port.unknown`. Prose in core-api.md §2-§4 and types.md §3.
- Examples: `leaxer-graph/examples/edit_demo.rs` with `support/` (fixture node specs from the node
  catalog in `fixtures/specs.txt`, a transaction builder) and two fixture documents.

**Evidence** (`$LEAXER_EVIDENCE_DIR/K2/`)

- `edit_demo.txt` — one agent-origin transaction (53 ops) builds the SDXL contract example from an empty
  document, equal to the example file (ignoring the id), wire shape of an op, JSON round trip; undo-all
  equals the empty document, redo-all the built one; 40 scrub steps are one history entry; an
  agent-style `set_selection` printed, undo restoring the selection after a delete and after a paste;
  refusals with message and JSON (an `Image` interface input refused with `interface.type`, arch
  mismatch, kind mismatch, cycle, range, choice, seed shape, unknown port, duplicate id, stale
  revision); `can_connect` answers; an edit that re-types a node reporting `types_changed` and the
  resulting `type.arch` diagnostic with its fix; insert on link, variadic ports, group/ungroup with the
  generated subgraph interface; 17 diagnostics from a fixture document covering 14 codes; migration of
  an old-major node on load; a table showing every `EditOp` applied, undone (document equal to before)
  and redone (equal to after); `set_viewport` never recorded.

**Deviations**

- `Item`/`SelectOp`/`Fragment`/`History` moved out of `session.rs` into their own files (public names
  unchanged). `Session::undo/redo` take an origin but always label the revision `Undo`/`Redo`.
- Transactions that change nothing are not recorded (see core-api.md §2). Interface binds and outputs
  that point at removed nodes are pruned by `remove_nodes`; collapse refuses nodes the interface exposes.
- `ports_from` (flow node ports derived from a body subgraph) is not resolved by the session: K5 supplies
  the flow specs and the port derivation (`Typer::spec` is the one place to extend); validation does
  check that the named body subgraphs exist (`flow.interface`) and `effect.in_accept`.
- Regex constraints are not enforced (no regex dependency); `list.length`, `vae.no_encoder`,
  `capability.missing`, `chain.split`, `effect.unapproved` are compile or run-time checks (K4, K6, K7).
- Expand drops reroutes and frames of the subgraph (nodes and their layout move into the scope).
  Subgraph call nodes whose interface type contains a type variable are not generic.

**Inbox**: no requests were open for the core lane.

**Open items for later packages**

- K3: implement `SpecSource::versions` and `ModelTypes::status` in the registry (`arch_parent` is unused).
- K4: interpret constants with `canonical_const` against `typer`'s bound port types; reuse `validate` for the
  errors it shares with compile.
- K5/K7: flow node ports from `ports_from`; `EngineApi::set_selection` forwards to `Session::select`.

### K2 follow-up (gap closure)

**Built**

- `apply/group.rs` expand: the body's reroutes and frames now move into the outer scope with the nodes
  (copies; the subgraph keeps its own for other calls). Colliding ids are regenerated deterministically (redo
  reproduces them), positions follow the same shift as the nodes, routes are re-keyed to the new destination
  nodes and point at the remapped reroutes, and a route that fed the call node's input is prepended to the
  inner route of each destination it feeds (the call's own route keys are dropped). Routes whose destination
  is no longer a link are not carried over. Collapse leaves frames in the outer scope.
- `constant.rs`: `constraints.regex` is enforced (the `regex` crate, already in the lockfile, with a bounded
  compile size; an invalid pattern in a spec is reported as an invalid value).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K2/edit_demo.txt`)

- Section 8 now also groups with an outer reroute/frame whose ids collide with ones inside the subgraph, ungroups,
  prints the outer reroutes, frames and routes (route re-keyed to the remapped reroute, 0 dangling), and shows
  undo then redo reproducing the same document.
- Section 5 shows a `filename_prefix` of `../out/x` refused by the regex constraint.

**Still open (belong to other packages, not closed here)**

- `ports_from` resolution: K5 (flow specs and port derivation). `list.length`, `vae.no_encoder`,
  `capability.missing`, `chain.split`, `effect.unapproved`: compile/run-time checks in K4, K6, K7.
- `SpecSource::versions` and `ModelTypes::status` in the real registry: K3. The edit_demo specs stay a
  fixture until the generated manifests declare those nodes.

## K3 — registry (2026-12-12)

**Built** (`leaxer-registry`; the skeleton's two files became `models/`, `nodes/`, `watch.rs`, `error.rs`)

- `nodes/`: `NodeRegistry::load`/`load_with` (built-ins first, then every plugin folder under the roots: a root
  that is itself a plugin or whose immediate subfolders are); per-plugin checks that disable a plugin with a
  diagnostic instead of failing the load (manifest version, plugin name, SDK range when the caller supplies the
  SDK version, `requires` missing or out of range, cascading to dependents); one version per plugin name (highest,
  earliest on a tie); stale-manifest warning (the host recomputes the sha256 of the canonical JSON of `nodes`);
  `resolve` (same major, highest minor ≥ requested), exact `SpecSource::spec`, `versions`, `arch` + `archs()` backed
  by `ArchRegistry::from_manifests` (refusals become diagnostics, the K1 open item), `search` (free text scored by
  id/title/category/port names/description, `category`, `accepts` via `connectable`, `produces` incl. arch-variable
  and list outputs, newest version only, deprecated left out, `try_search` reports an unparsable type),
  `subgraph_nodes` (file existence and path containment); `impl_hash` = blake3(version, source-tree hash, lock
  hash) with the host's own tree hash (hidden entries, `__pycache__`, `*.pyc`, `uv.lock` excluded, symlinked folders
  not followed, lock path confined to the plugin) and a built-in variant; `FolderWatcher` (debounced, shared).
- `models/`: `header.rs` (bounded safetensors reader; GGUF v2/v3 reader that skips tokenizer arrays; both return
  tensor name → dtype + shape, GGUF shapes reversed to framework order, dominant dtype by parameter count), `detect*.rs`
  (the §6 table: SDXL checkpoint incl. the 2816-wide `label_emb` check and prediction markers, FLUX transformer dev /
  schnell / fill / 128-wide variants, SD-family and FLUX VAEs with `decoder`/`encoder` capabilities, CLIP-L, T5-XXL
  (safetensors and GGUF), LoRA flavours kohya/LoCon/LoHa/LoKr/XLabs/diffusers with architecture from key naming,
  pickles and `.cube` by folder/extension, fingerprint for everything else), `hint.rs` (ComfyUI folder hints,
  `ultralytics/bbox|segm` subtype), `walk.rs` (hidden entries skipped, symlink loops guarded), `index.rs` (atomic,
  owner-only, rule version recorded), `hash.rs` + `registry.rs` (`scan`, `list`, `resolve`, `hash_now` limited to indexed
  files, `hash_pending` on N threads smallest first with the index persisted per file, `start_hashing` job with cancel,
  `watch` = debounce → rescan → background hashing → callback, `ModelTypes` impl for `leaxer-graph`).
- Examples: `scan` (model roots from the dev config), `plugins` (real plugins + synthetic folders), `watch_demo`
  (synthetic tiny safetensors in a scratch folder).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K3/`)

- `scan-run1.txt` — cold run over both configured roots: 96 files scanned in ~0.3 s, all 96 hashed (about 150 GiB, 79 s,
  4 threads), every file with kind/arch/prediction/dtype/adapter/capabilities/hash prefix/rule, unsupported reasons,
  summary by kind, VAE encoder table, and the non-SDXL-in-checkpoint-folder list (the one DiT is listed unsupported with
  its fingerprint; the v-prediction + ztsnr checkpoint reads `v_ztsnr`, the other `eps`; FLUX dev/schnell fp8 and dev GGUF
  Q8_0/Q4_K_S, T5 GGUF Q8_0 detected; other-family LoRAs, VAEs and diffusion models unsupported). One SHA-256 was
  cross-checked against `sha256sum`.
- `scan-run2.txt` — second run: index loaded with 96 hashes, scan 2 ms, "96 reused, 0 computed, 0.00 s"; the listing is
  identical to run 1; `hash_now` answers from the cache in microseconds and refuses a path outside the index.
- `plugins.txt` — the two committed plugins (impl hashes, 8 architectures, the missing subgraph file reported as a
  warning), searches by text, `accepts` and `produces`, a refused type filter; synthetic folders: cascade of disabled
  plugins (missing, out of range, dependent), shadowed duplicate, stale manifest warning, version resolution table
  (1.0/1.1/1.2/1.3/2.0/3.0/0.9 against installed 1.0, 1.2, 2.0), SDK-range disabling, impl hash unchanged on reload and
  on a `__pycache__` file, changed by a source edit and by a lock change.
- `watch_demo.txt` — watcher over a scratch flat root: arrivals trigger scan + background hashing; a full VAE, a truly
  decoder-only VAE (`encoder` absent), a VAE with `encoder.*` but no `quant_conv.*` (`encoder` absent), a 16-channel
  autoencoder (`encoder` present), a truncated download (listed unsupported, no failure), a replaced file (changed,
  rehashed, capability follows), a deletion, and hidden/non-model files causing no update.

**Deviations from the contracts** (contract text updated in the same commits)

- `read_safetensors_header` returns a typed `Header` (name → dtype + shape) instead of the raw JSON map, and `detect` takes
  `(FileFormat, Option<&Header>, &FolderHint)`; the old `header_keys` slice signature could not express shapes.
- Inbox request from N1 (`quant_conv`): the SD-family `encoder` capability now needs both `encoder.*` and `quant_conv.*`.
  The 16-channel FLUX autoencoder has no quant conv by design, so its `encoder` needs `encoder.*` only (types.md §6).
  Both SD-family VAEs found here carry both key sets and read `encoder`; the decoder-only paths are shown on synthetic files.
- Header wins over folder: a FLUX transformer placed in a `checkpoints` folder is kind `diffusion_model` (not offered as a
  checkpoint, but usable by LoadDiffusionModel); an unrecognised file there stays kind `checkpoint` and unsupported.
- New detection facts: text encoders carry `subtype` `clip_l`/`t5xxl`; an SDXL base needs `label_emb` with 2816 inputs (the
  refiner and UNet-only files are listed unsupported).
- plugin-manifest.md gained §6 (registry behaviour); the old §6 example is now §7.
- New dependency `blake3` in `leaxer-registry` (already in the lockfile) and dev-dependency `toml` for the `scan` example.

**Inbox**: handled the N1 request (done as above); the W3 note on the supervisor API needs no change in core files
(K6/K7 consume `NodeRegistry::plugins()` roots and manifests for `EnvManager::plan`).

**Open items for later packages**

- K4: subgraph-implemented node types (`subgraph_nodes`) are listed and path-checked, but their typed ports come from
  the document interface when the compiler inlines them; they do not appear in `resolve`/`search` yet. The
  `FaceDetailer` document does not exist in the detect plugin yet (reported as a warning).
- K7: the config layer should pass the SDK version to `NodeRegistry::load_with`, the plugin roots to `watch` via
  `FolderWatcher` (reload on change), and the index path (user data folder) to `ModelRegistry::open`.
- Windows: file mtimes, symlink handling and the owner-only index mode were written portably but not run there.

## K4 — compiler (2026-12-12)

**Built** (`leaxer-compile`, one module per step; plus small additions in `leaxer-graph` and `leaxer-registry`)

- `prepare.rs`: declarative migrations of older majors (`migration.applied`), interface overrides
  (`CompileOptions.inputs`, checked against the interface port type) and `node:port` overrides (`set`).
- `inline.rs`: spec resolution (exact, else newest compatible minor, else `SpecSource::subgraph_node`),
  inlining of `@sub/…` calls (`$in` → caller input or interface default) and plugin subgraph nodes (interface
  binds override inner inputs), scoped paths `n_call/n_inner`, recursion and scope-cycle refusal, muted or
  bypassed calls kept as stand-in nodes, flow nodes typed through `leaxer_graph::flow_ports`.
- `modes.rs`: muted cascade (fed only by removed nodes, or losing a required input; optional inputs left out),
  bypass aliasing to the first input whose type fits without a map.
- `check.rs`: topological type check with `type_node` (bind rules from constants and resolved model archs),
  link/const-only, constants (`check_const`), required inputs, `model.missing`, capability propagation
  (`caps_from`, whole-type-variable outputs) with `vae.no_encoder` / `capability.missing`, model files behind
  handles per handle kind (sizes for resources).
- `seeds.rs` + `seed_state.rs`: fixed / increment (`SeedState::next` + `run_index`) / random (OS RNG, < 2^53),
  written into the flat graph and the resolved document; `JsonSeedState` (atomic JSON file or in memory).
  `auto` constants resolved from `arch_defaults` by the variants the node's arch-typed outputs reach.
- `fold.rs`: `Folder::fold` for pure Rust nodes with constant inputs (aliases to constants), `Folder::want` for
  lazy inputs (`Switch`), `If` with a constant `cond` keeps only the inputs the chosen body reads.
- `prune.rs`: targets (`AllOutputs`, `Nodes` incl. call paths, `Interface`, body outputs) and reachability,
  once before the type check and once after folding.
- `maps.rs`: implicit-map grouping with fusion (element-only links from the region, convexity check).
- `assemble.rs`, `hash.rs`, `place.rs`: plan assembly in topological order of nodes and regions, lifted maps
  as `leaxer.flow@1.0/Map` regions (`in<k>` parameters, `over`, `out<k>` outputs), flow regions compiled
  recursively (`Map`, `Loop`, `If` with `otherwise`/`chosen`, `Retry` with `on_exhausted`), cache keys
  (contract §6 encoding, impl hash, `{kind, sha256}` for model files, key taint below uncacheable nodes),
  region keys over body digests, `element_key`, idempotency keys, placement (priority, platform, Python
  environments) with resources, `chain.split` warnings. `print.rs`: `Plan::render`.
- `plan.rs`: `Body` (nodes, regions, outputs) for region bodies, `PlanNode.coercions`, `RegionKind::If { otherwise,
  chosen }`, `NodePath: Display`.
- `leaxer-graph`: `flow.rs` (`flow_ports`, `FlowKind`, `flow_body`, `map_over`), `SpecSource::subgraph_node`.
- `leaxer-registry`: subgraph-node documents parsed at load and served by `SpecSource::subgraph_node`; SDXL
  checkpoints carry their embedded VAE's capabilities; one encoder rule for all KL autoencoders (N2 request).
- Example `compile_demo` with `examples/support/` (registry over `python/plugins` layered over fixture
  manifests, fixture model resolver and folder) and `examples/fixtures/` (core, detect, std, flow manifests
  from the catalog; FaceDetailer document; a regions graph).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K4/`)

- `compile_demo.txt` — node origin table (generated manifest: `Sampler`; std/flow fixtures as built-ins;
  catalog fixtures for the rest; FaceDetailer fixture document) and impl hashes; full plans of both contract
  examples (FaceDetailer inlined, its MaskGrow → CropToMask → VAEEncode → SetLatentNoiseMask → Sampler →
  VAEDecode chain fused into one map region over the split masks, Seed folded into every consumer, defaults
  listed, placement `worker[torch]`, resources with model sets); `max_length` resolved to `"512"` with the dev
  transformer and `"256"` with a schnell one (plan and resolved document), an explicit 512 kept; moving a node
  and retitling another: 0 of 29 keys changed; `n_hires.steps` 20 → 24: 10 changed, equal to `n_hires` and its
  downstream, 0 region-body keys changed; same for `n_fpos.guidance` in the FLUX graph; `vae.no_encoder` when
  the face detailer gets the decoder-only VAE; `model.missing` error; regions graph (Loop region with state_text carried and collect_text gathered, bypassed LoRA resolved to
  the checkpoint, muted upscale chain pruned, Switch lazy input pruned and folded, `If` constant with the
  else-only upstream pruned, `Retry` body, `Map` body, four-node fused implicit map ending in SaveImage),
  with the list of document nodes not in the plan; increment seeds 1000, 1001, 1002 across commits and +2
  with `run_index 2`; random seeds changing keys, the resolved document holding the fixed value; targets
  (all outputs, interface outputs, a single node) and overrides (interface, `set`) with two refused overrides.
- `scan-checkpoint-caps.txt` — K3's `scan --no-hash` over the configured roots after the registry changes:
  both SDXL checkpoints read `caps=[decoder,encoder]` with the embedded-VAE note in the rule; real VAEs unchanged.
- `watch_demo-encoder-rule.txt` — K3's watcher demo on synthetic files with the N2 rule: decoder-only, encoder
  without quant conv but with post quant conv (decoder only), FLUX AE and an SD VAE without any quant convs (can
  encode).

**Deviations from the contracts** (contract text updated in the same commits)

- Plan shape: `Region.body` is a `Body` (not a whole `Plan`); `RegionKind::If { otherwise, chosen }`;
  `PlanNode.coercions`; `PlanNode.ty` is the installed version; inputs include spec defaults.
- `CompileOptions` gained `set` and `environments`; `Folder` gained `want` (default `None`); new public
  `NoFolding`, `JsonSeedState`, `SEED_LIMIT`, `element_key`, `short_key`, `Plan::render`.
- Pruning also runs before the type check (core-api.md §5 details); muted cascade includes nodes losing a
  required input (graph-format.md §2); a model file the resolver does not know is an error at compile.
- Cache keys: model-file constants encode as `{kind, sha256}`; field encoding and region keys spelled out;
  idempotency key over the node hash (core-api.md §6). New diagnostic codes `node.unavailable`, `seed.per_call`.
- Subgraph-node documents: interface semantics written into graph-format.md §3; registry parsing in
  plugin-manifest.md §6. Checkpoint capabilities and the single encoder rule in types.md §6 (detection version 4).
- Cargo: `rand`, `tracing` in `leaxer-compile` (workspace deps), `rmp-serde` moved to dev-dependencies,
  `leaxer-registry` as a dev-dependency for the demo (Cargo.lock gains three lines).

**Inbox**: N2's encoder-rule request done (086eebc); W3/W4 notes are information for K6/K7. Sent to nodes: what
the compiler reads from their manifests and the FaceDetailer document shape (fixture to copy).

**Open items for later packages**

- K5: real `std_manifest`/`flow_manifest` replace the demo fixtures; a `Folder` (fold + `want` for `Switch`,
  wildcards fold per seed); hook `flow_ports` into `Typer` so the editor shows flow-node ports.
- K6: execute `Body`/regions (Map zip with length-1 broadcast and `list.length`, `element_key`, Loop `state_*`,
  Retry `attempt`/`seed + k` and held effects, `If.chosen`), apply `PlanNode.coercions`, commit `plan.seeds`
  when a job starts, move values across environments on `chain.split`.
- K7: `ModelResolver` over `ModelRegistry` (hash unhashed files first), `impl_hashes` from `NodeRegistry` with the
  lock hash from `EnvManager::info` (W3 note), `environments` from `EnvManager::env_of`, `JsonSeedState` at
  `<data>/seed-state.json`, `RunRequest.set` parsed into `CompileOptions.set`. Input files (`File` constants)
  enter keys as path plus the `sha256` the reference carries: K7 should fill `FileRef.sha256` before compiling, or
  an edited input image with the same path would hit a stale cache entry.
- Editor typing of plugin subgraph nodes (`FaceDetailer`): `Session` validation does not know their ports yet
  (`Typer::spec` should synthesise them from `SpecSource::subgraph_node`'s interface); the compiler inlines them.
- Not run with real generated manifests for nodes other than `Sampler` (they are not declared yet); placeholder
  models only (no files are read by the compiler).

## K4 gap pass — compiler fixes and evidence (2026-12-12)

**Built** (commits on lane/core after 8af503f)

- f0c96a2 `fix(leaxer-compile)`: region keys follow body cacheability. `Built` carries `cacheable` per body node and
  `effects` (an effect node in the body or a nested region); a Map/Loop/Retry/If or lifted implicit-map region gets no
  key when its body holds an effect or hands back an output without a key, and its readers lose their keys.
- 25da084 `fix(leaxer-compile)`: flow bodies get the capabilities and model sets of their bound values. The flow node
  records per parameter what the outer graph knows (`Facts`: caps, model files and sizes, source node);
  `check_caps`, `caps_of`, `models_of` and `place::resources` read `FIn::Param` like links, so `vae.no_encoder`
  fires inside explicit bodies and body nodes list the models behind their parameters.
- 993ad5f `refactor(leaxer-compile)`: the 1390-line core fixture is three manifests by catalog section (392, 576 and
  502 lines with LoadImage); plans and keys unchanged.
- 630abbb, a8ba56e `feat(leaxer-compile)`: compile_demo sections 9 (side effects) and 10 (explicit Map body with model
  handles as parameters), demo-only builtin plugin `leaxer.demo` (Notify with `effect`, Clock with `cache: none`,
  ShowText), `--plugins <dir>` to read the generated manifests from another plugin folder.
- 3a8f22e `feat(leaxer-compile)`: input files keyed by content. `CompileOptions.files: &dyn InputFiles`; `InputDir`
  reads relative paths from the document's input folder (absolute paths as given), SHA-256 per file, re-hashed when
  size or modification time changes. Every `File` constant (lists too) carries the hash in the plan and the key; an
  unreadable file is `file.missing`. LoadImage added to the core fixture from node-catalog.md; demo section 11.
- 4a1a60c `feat(leaxer-graph)`: editor typing of flow and plugin subgraph nodes. `Typer::instance_spec` applies
  `flow_ports` to flow nodes; `Typer::spec` synthesises a plugin subgraph node's spec from its document interface
  (outputs typed inside the document). Validation reports a body that does not fit as `flow.interface` and accepts
  subgraph outputs that pass an input through (`$in`). 573a00f: demo section 12.

**Evidence** (`$LEAXER_EVIDENCE_DIR/K4/`)

- `compile_demo-gaps.txt` — full compile_demo run after the fixes. Sections 1–8 are unchanged from
  `compile_demo.txt` apart from the random seeds. §9: `n_notify` has no key and an idempotency key that is the same across
  compiles; `n_after`, the viewers reading it, `n_each[map]` (implicit map over Notify), `n_map_fx` (effect output),
  `n_map_side` (effect beside a pure output), `n_loop` and `n_if` (Clock in the body) and their readers have no
  key; `n_map_pure` and its reader keep theirs. §10: body VAEEncode/VAEDecode list the VAE file (0.34 GB), Sampler the
  checkpoint (6.94 GB); with the decoder-only VAE bound: `vae.no_encoder at n_e … from n_vae (passed in as $vae)`. §11:
  plan constant carries the file's SHA-256; the same file keeps the key; editing it in place changes `n_load` and exactly
  its downstream (4 of 5); removing it gives `file.missing`. §12: 0 diagnostics for the contract example, regions and
  vae_map graphs; FaceDetailer, Map, Loop, If, Retry ports printed; a Vae linked into FaceDetailer.image is
  `type.mismatch`; a Map whose `over` names no body input is `flow.interface`.
- `compile_demo-before-gapfix.txt` — the same §9/§10 graphs built against the compiler before the fixes (regions holding
  effects or cache: none outputs keyed, body models empty and 0 GB, decoder-only VAE in the Map body compiled) and §12
  before the Typer change (FaceDetailer `node.unknown`, flow body ports `port.unknown`, links from flow outputs
  missing). §10 there still bound the checkpoint's VAE (before a8ba56e).
- `compile_demo-nodes-lane-manifests.txt` — compile_demo with `--plugins` on an export of lane/nodes 7a20e4c: the
  generated manifests there declare only Sampler as well; everything else still comes from fixtures (plans identical
  except the `leaxer.core` implementation hash and the keys that follow it).
- `edit_demo-after-typer.txt` — K2's edit_demo after the Typer change: same as K2's evidence except generated ids
  and one new, correct `flow.interface` on `n_retry2` (its body lacks `attempt`/`seed`).

**Deviations from the contracts** (contract text updated in the same commits)

- core-api.md §6: region keys are None for bodies holding an effect or returning an uncacheable output; `File`
  constants encode `{path, sha256}` with the hash the compiler reads. §5: `CompileOptions.files`; parameters carry
  capabilities and model files into bodies. §4: new code `file.missing`; the editor types flow and subgraph nodes.
- Public additions: `InputFiles`, `InputDir` (leaxer-compile), `Typer::instance_spec` (crate-internal).
- `leaxer-compile` depends on `sha2` (workspace dependency; Cargo.lock gains one line).

**Inbox**: no requests addressed to the core lane since K4; sent nodes a note on checking their manifests with
`compile_demo --plugins` (lane/nodes still declares only Sampler and names a FaceDetailer document it does not ship).

**Open items**

- Real manifests: on lane/core and lane/nodes (7a20e4c) only Sampler is generated; every other core/detect node, the
  std/flow specs and the FaceDetailer document are still fixtures. Rerun `compile_demo --plugins` when the nodes lane
  declares them (nodes N-packages) and when K5 ships `std_manifest`/`flow_manifest`.
- K5: the real `leaxer-std` `Folder` (fold, `want` for Switch, wildcard folding per seed) replaces `DemoFolder`.
- K6: plan execution semantics (regions, `element_key`, coercions, committing seeds at job start, `chain.split`).
- K7: pass `InputDir::new(<document input folder>)` as `CompileOptions.files` and keep one per folder across compiles
  (its size/mtime memo avoids re-hashing large inputs).

## K5 — Rust nodes: `leaxer-std` (2026-12-12)

**Built**

- `leaxer-std`: `std_manifest()` / `flow_manifest()` (specs built in code with `json!`, real `manifest_hash`, so the
  registry's builtin implementation hash is stable), the node table (`node(entry)`, 15 `std.*` entries; `flow.*`
  entries belong to the engine's regions), `StdFolder` (`leaxer_compile::Folder`: the same node code the engine runs,
  fed constants; one per compile, holding the document's banks and the wildcard folders).
  Modules: `manifest/` (std, flow), `nodes/` (prim, text, choice, math, list), `wildcard.rs` (engine), `banks/`
  (bank syntax, `BankSource`: document banks first, then folders, with path/symlink/size limits), `rng.rs`
  (ChaCha8 stream per draw keyed by SHA-256 of (domain, seed, node path, draw); index by rejection sampling so
  results do not depend on a rand version), `args.rs`, `value.rs`, `fold.rs`.
- Wildcard engine: `{a|b|c}` (nesting, empty alternatives), `__bank__` with recursion to depth 8, escapes, multi-line
  entries (`---` blocks), `#` comments, 4096 draws / 1 MiB output limits.
- RandomChoice (`bank` + `bank_file`, `count`, `unique`), StringTemplate (`{0}` / `{label}` via a new optional `names`
  port), StringConcat, Switch (lazy; `want` selects `values.<index>`), Math (12 ops, `float` + truncated `int`),
  Compare (bounded `T`), MakeList / ListIndex / ListLength (route worker handles too).
- Compiler: `Folder::fold` returns `Result<Option<_>, String>`; an error is `fold.failed` on the node, reported only
  if the node survives the second prune (a Switch that does not select it hides it) and only when no other error is
  already reported. `compile_demo` now runs on the real std/flow manifests and `StdFolder`; the hand-written fixtures
  and `DemoFolder` are gone.
- Contract change (core-owned): `NodeSpec.require_any` (groups of optional inputs of which one must be set) with
  `NodeSpec::unmet_groups`, checked by `leaxer-graph` validation and the compiler as `input.required`; schema
  regenerated. Contract text: plugin-manifest.md, core-api.md (§4 `fold.failed`, §5 folding), std-nodes.md (rewritten:
  every node's semantics, wildcard grammar, bank syntax and safety, code entry points).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K5/`)

- `std_demo.txt` — `cargo run -p leaxer-std --example std_demo`: (1) both manifests listed with ports, registry loads
  them with 0 diagnostics; (2) bank parsing of block and line files; (3) the primitives-only graph (18 nodes: Seed,
  Wildcard over a document bank with multi-line entries, a referenced bank file, folder banks with `---` blocks and
  nested `{a|b}`/`__bank__`, RandomChoice from inline text + file, StringTemplate with names, Math, Compare, lazy
  Switch whose unselected input would fail, MakeList/ListIndex) compiled for seeds 1–5: only the 7 viewer nodes remain,
  their constants printed per seed; seed 1 recompiled gives identical text and key, keys differ per seed;
  (4) engine: nesting, escapes, uniform distribution (1017/997/986 over 3000 seeds), other node path gives another
  draw, depth-8 error, unknown bank, unclosed brace, `../` name refused; (5) a symlink out of the folder refused;
  (6) compile diagnostics: `fold.failed` for the node a Switch selects, division by zero, `input.required` naming
  bank/bank_file, unique count over entries, changed bank file hash as a warning; (7) `node().run` with handles
  (Switch, MakeList, ListIndex route them), wildcard at run time, `Cancelled`.
- `compile_demo-real-std.txt` — compile_demo on the real manifests; every section's diagnostics match
  `K4/compile_demo-gaps.txt`; the contract example's wildcard and template now fold into the prompt (21 plan nodes
  instead of 23).

**Deviations from the contracts** (contract text updated in the same commits)

- plugin-manifest.md: new `require_any` (needed for "at least one of bank / bank_file" as `input.required`).
- core-api.md: `Folder::fold` signature and `fold.failed` (a folding node can fail with a message).
- std-nodes.md: StringTemplate gained the optional `names` input (the catalog's `{label}` had no source for labels);
  `Switch` selects by instance name `values.<index>`; Math `int` = truncation, `mod` floored; RandomChoice does not
  wildcard-expand its entries; `expand_wildcards` takes a fallible bank lookup and `RustCtx` carries a
  `BankSource` (document banks + folders + input folder) instead of `wildcard_dirs`.

**Inbox**: no requests addressed to the core lane since the K4 gap pass (status line appended to the inbox).

**Open items**

- Not demonstrated: the editor-side `require_any` check (`Session::validate`) has no demo run; the compiler path is shown.
- Flow nodes have no Rust implementation here by design; K6 executes regions. K6 builds `BankSource` from
  `RuntimeConfig.wildcard_dirs` and the document's `banks`, and `with_input_dir` from the document's input folder.
- K7: build one `StdFolder` per compile (`BankSource::new(dirs).with_document(&doc.banks).with_input_dir(..)`) and
  show `BankSource::take_warnings()` (changed bank file hash) as compile warnings.
- Wildcard weights (`2::a`) and bank-name case folding are not part of the contract and are not implemented.

## K6 — runtime: `leaxer-engine` (2026-12-12)

Merged `lane/workers` (W3, W4) first (no conflicts).

**Built** (`crates/leaxer-engine`)

- `runtime.rs` / `queue.rs`: `Runtime` (enqueue, cancel, snapshot, jobs, `wait`, `failure_fix`, `manifest`, `ledger`,
  `cache_usage`, `environments`/`impl_hashes` for `CompileOptions`, `plan_environments`, `set_seed_state`,
  `set_rust_nodes`, `shutdown`); the queue compiles a job at the head, commits its seeds when it starts, runs jobs with
  worker nodes one at a time and Rust-only (or fully memory-cached) jobs at once; worker lifecycle and log lines are
  forwarded as `worker_state` / `log` events.
- `exec/`: on-demand evaluation per body instance (`body.rs`), one node with cache lookup before its inputs, effect
  approval and ledger, caching and output records (`node.rs`), Rust nodes on the blocking pool with worker values as
  handles and lazy inputs through `want` (`rust.rs`), worker nodes through the run queue with input conversion
  (model files with host paths, cross-environment export/import, lazy import of disk hits), progress/preview/log
  forwarding, cancel, one OOM retry with `hints.oom_retry` and a fix (`worker.rs`, `convert.rs`), regions Map (zip,
  broadcast, concurrent elements), Loop (`state_*` / `collect_*`), If, Retry (accept first, effects only in the
  accepted attempt, `on_exhausted`) (`regions.rs`), cache stores (`store.rs`), job state and events (`job.rs`).
- `sched.rs`: per-environment run queue with the contract's scoring (chain continuation, all models resident per
  `model_state`, same model set, depth, priority/FIFO), swap log, prefetch of the next distinct model set (`tier: cpu`),
  the single GPU lease and `trim_vram` before GPU tasks whose estimate exceeds free VRAM; `RunOrder::Fifo` for comparison.
- `cache/`: memory LRU (validity against the live worker, release on eviction) and the disk cache (bit-exact
  safetensors, SHA-256 checked on read, LRU by bytes); `ledger.rs` (effects ledger, JSON lines); `outputs.rs` (output
  records, PNG embedding when missing, sidecars, output hashes); `png_meta.rs` (iTXt/zTXt/tEXt reader,
  `graph_from_png`, `manifest_from_png`, `embed`); `manifest.rs` (sidecar path, RFC 3339 time, app info).
- Example `examples/runtime_demo/` (`main.rs`, `support.rs`, `graphs.rs`): scenarios cache, png, cancel, kill, swap,
  retry, oom on the CPU with the diagnostic worker plugin; a demo plugin (Rust) with a side-effect `Notify` node and a
  `ShowText` viewer.

**Evidence** (`$LEAXER_EVIDENCE_DIR/K6/`; `CUDA_VISIBLE_DEVICES` empty, worker device `cpu`; the environment was built
in the core lane's data dir with `LEAXER_UV_CACHE_DIR` pointing at the machine's uv cache and downloads approved once)

- `cache.txt` — run 1 computes 7 nodes (TensorSource exported via shm and stored in the disk cache, 787509 bytes);
  run 2 in the same runtime: all 4 targets cached (hits 4, misses 0), output file SHA-256 identical; run 3 in a fresh
  runtime and worker pool: TensorSource is a disk hit, imported into the new worker (shm), the worker's TensorDigest of
  the imported tensor equals TensorSource's own digest (a0a40e1a…), and the PNG pixel SHA-256 equals run 1's.
- `png.txt` — the SavePng output carries `leaxer.graph` (the 7-node resolved graph) and `leaxer.manifest` (job, seeds,
  plugins, worker env with python/torch/device `cpu`/lock hash); the sidecar lists the output with the file's SHA-256.
- `cancel.txt` — Sleep (50 × 200 ms) cancelled at step 10: job `Cancelled` 200 ms later, node `failed: cancelled`; the
  next run uses the same worker pid.
- `kill.txt` — `kill -9` of the worker mid-task: job `Failed`, kind `worker_crashed`, last stderr lines in the detail,
  the reader `Skipped`; the next run restarts the worker after the 1 s backoff (new pid) and succeeds.
- `swap.txt` — Map over 4 prompts, each element using fake model A and model B (RAM budget 600 MiB, models 400 MiB):
  scored order runs every A task, prefetches B, then one swap to B (1 swap); FIFO order for comparison: 5 swaps.
- `retry.txt` — Retry with accept = (worker Echo of attempt ≥ 2) and a side-effect Notify in the body: attempts 0 and 1
  rejected without the effect, attempt 2 accepted and notified once (ledger entry `n_retry[2]/n_fx`, one line in the
  notification log); run 2 re-runs every attempt (cache off) and the ledger stops the repeat; run 3 without approval
  skips the effect and its reader (`effect.unapproved`), the other outputs still shown.
- `oom.txt` — Crash(out_of_memory): retried once with `oom_retry`, then `Failed` kind `out_of_memory` with the worker's
  hint and a `fix:` line; `failure_fix` is None here (no loader with `memory_mode` in the graph).

**Deviations from the contracts** (core-api.md §8 "Runtime details" and §9 updated in the same change)

- `RuntimeConfig` gained `memory_cache_entries`, `ledger_path`, `run_order` and `RuntimeConfig::new(data, outputs)`;
  `JobSpec` gained `input_dir`; `JobId::fresh()`; `Runtime::new` must run inside a tokio runtime.
  `ErrorSummary`, `JobSnapshot`, `RunEvent`, `OutputRecord` are unchanged (other lanes construct them), so the OOM fix
  is `Runtime::failure_fix` plus a `fix:` line in `detail`, not a field.
- Release: values held by a cache are released on eviction; resident values no cache keeps are released when the job
  ends (not at their last consumer).
- Disk cache only for `cache: disk` nodes (the manifest field decides); the demo declares the diagnostic TensorSource
  `cache: disk` in its own spec source because no CPU node declares it.
- Effects without approval are `Skipped` (not an error); the run-time idempotency key adds the instance path and an
  input identity digest to the plan key (a map element or an attempt is its own effect).
- The engine embeds `leaxer.manifest` / `leaxer.graph` into PNG outputs that lack them (the diagnostic SavePng does not
  write them; core SaveImage does).
- The "diagnostic effect node" of the evidence is the demo plugin's Rust `Notify`; `leaxer.diag` has no effect node.

**Inbox**: no requests addressed to the core lane since K5. Used the W3/W4 information notes (plan → env_of →
`WorkerPool::ensure`, lock hash from `EnvManager::info`, `export_auto`/`import_auto`, `model_cmd`, `oom_retry`, worker
lifecycle `Display` as `worker_state`); status line appended to the inbox.

**Open items**

- Not demonstrated on CPU: GPU lease contention between two environments, `trim_vram` (no VRAM figures without a GPU),
  chain-continuation scoring (no `chain` node on CPU), cross-environment export/import (one environment here), the
  `failure_fix` transaction (needs a loader with `memory_mode`), Rust-only jobs running beside a worker job.
- Compiler (K4 code, core lane): a whole-type variable fed only by a constant (diagnostic `Echo` with a constant
  `value`) stays unbound, its output has no type, and the reader's link compiles to the constant `null` without a
  diagnostic. The demo avoids it; it should bind the variable from the constant's type or report `type.unbound` as an error.
- K7: build `RuntimeConfig::new(<data>, <outputs>)` from config, call `set_seed_state` with the JSON seed store, pass
  `Runtime::environments()` / `impl_hashes()` into `CompileOptions`, wire `EnvError::DownloadRequired` to an approval,
  map `failure_fix` into the UI/MCP error, and call `shutdown` on exit.

## K6 gap pass — runtime fixes and evidence (2026-12-12)

Merged `lane/workers` (W5: `leaxer.diag` `EffectWrite`, `FakeMemoryModelLoad` / `FakeMemoryModelUse`, `ctx.effect`,
`ctx.oom_retry`). This section supersedes the K6 lines above where they differ (release, the effect node of the
evidence, `failure_fix`, the open items).

**Gaps and where they are closed**

- Cancel lost during worker start-up or input transfer: c87f682 (cancel flag checked before each input and right before
  `Execute`; `Execute` runs in a biased select with the flag, so the `Cancel` always reaches a registered task;
  `abort_running` gone) and 3421c2b (the worker start runs in its own task: a cancel ends the worker task at once and
  the start goes on for the next task; values imported for a task are released when the job ends).
- Head-of-line blocking in the job queue: 44279b4 (the dispatcher polls the slot's acquire once, keeping FIFO order, and
  hands the wait to the job's task).
- Prefetch against swap minimisation: ecb97e2 (a prefetch is sent only when the missing models fit into the cpu tier's
  free room from `model_state` and the RAM budget; it never evicts; residency by exact key).
- Release at the last consumer vs the contract: b8b80e6 (values no cache keeps are released when their body instance
  ends; the Executor bullet and the Caches paragraph of core-api.md §8 state the same behaviour).
- `failure_fix` never exercised: 55c5c44 (`ErrorSummary.fix`), b9e29ac (one mode down), 4d61fc0 (the memory mode of a
  node is that of the loader feeding it, so the auto retry runs for a model-using node; a non-auto failure carries the
  fix too), evidence with the diagnostic loader below.
- Effect-node evidence: e67ba6f (the run-time idempotency key no longer includes the fresh nonce of a `cache: none`
  node's run identity: with `EffectWrite`, which is `cache: none`, every run had a new key and the ledger never stopped
  a repeat), 65feff5 (`retry-diag`). No inbox request was needed: W5 delivered the nodes.
- DRY / robustness: 84f24b1 (`hex`, `run_ident` once in `value.rs`), ecb97e2 (`resident()` compares keys exactly).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K6/`, all re-run on this branch after the merge; `CUDA_VISIBLE_DEVICES` empty;
`first-pass/` keeps the first K6 run)

- `retry-diag.txt` — Retry with `leaxer.diag` `EffectWrite` in the body: attempts 0 and 1 rejected and the effect node
  never scheduled for them; attempt 2 accepted, the worker gets `Execute.effect` (`approved`, key 97419ab4…), writes one
  file, ledger entry `n_retry[2]/n_fx`; run 2 (cache off, every attempt re-runs): same key, "already ran … not repeated",
  still one file; run 3 unapproved: `effect.unapproved`, the effect node and its readers skipped.
- `retry.txt` — the same with the demo's Rust `Notify` (one notification line over three runs).
- `oom-diag.txt` — `FakeMemoryModelLoad` (1536 MiB) → `FakeMemoryModelUse` on a 1024 MiB pretend card: `auto`: out of
  memory in gpu, the one retry (`oom_retry`) fits in model_offload (768 of 1024 MiB), job `Succeeded`; `gpu`: fails
  `out_of_memory` with `ErrorSummary.fix` = `Runtime::failure_fix` = `SetInput n_load:memory_mode = "model_offload"`,
  applied through an editing session (revision 1), the fixed document runs `Succeeded` and offers no fix.
- `oom.txt` — the diagnostic `Crash` behind the demo's loader stand-in: retried, fix applied, next fix one mode lower.
- `swap.txt` — Scored: 1 scheduler swap, worker loads 2 first + 1 reload = 3, prefetch declined once (200 MiB free of
  the 600 MiB budget, never evicts); FIFO: 5 swaps, 2 + 5 reloads = 7 loads. Worker reloads equal scheduler swaps.
- `swap-restart.txt` — after a worker restart the prefetch fits and is sent: 1 swap, 0 reloads.
- `queue.txt` — job 1 (Sleep 3 s) and job 2 (Sleep 1 s) need the worker, job 3 is Rust only: job 3 finishes at once
  while job 1 runs and job 2 is queued; job 2 starts when job 1 ends.
- `cancel-start.txt` — cancel while the worker starts: job `Cancelled` 0 ms after the cancel, the worker comes up and
  runs the next job. `cancel.txt` — cancel mid-step: `Cancelled` at once, same worker pid.
- `kill.txt`, `cache.txt`, `png.txt`, `release.txt` (one release per map element), `typing.txt` — as in the first
  pass, re-run.
- `bounds-before.txt` / `bounds-after.txt` — `cargo run -p leaxer-graph --example bounds_demo`: before 0e1e812 the
  swapped range panics ("min > max"); after it, three `input.range` errors, a clamp fix only for the max-only and
  ordered ranges.

**Deviations**

- The committed leaxer.core manifest (nodes lane) is stale after leaxer-sdk 6ac93e9, so any worker that loads it refuses
  to start. The evidence ran with a locally regenerated copy of that file (`python -m leaxer build-manifest`), restored
  afterwards and never committed; request sent to the nodes lane. Until it lands, `runtime_demo` fails at worker start.

**Inbox**: A3's "validation panics on unordered bounds" DONE in 0e1e812 (status line appended). Sent to nodes:
regenerate the leaxer.core manifest.

**Open items**

- Not demonstrable on CPU (unchanged): GPU lease contention between two environments, `trim_vram`, chain-continuation
  scoring, cross-environment export/import.
- K7 items as listed in the K6 section.


## K6 gap pass 2 — ErrorSummary break notice and ledger log (2026-12-12)

**Gaps and where they are closed**

- `ErrorSummary.fix` (55c5c44) breaks lane/mcp: `crates/leaxer-ipc/src/stub.rs` (lines 81-86 on lane/mcp) builds
  `ErrorSummary { node, kind, message, detail }` as a struct literal, so merging lane/core into lane/mcp or X1 fails
  with E0063 "missing field `fix`". Request appended to the mcp inbox: add `fix: None` at stub.rs:85 (or build it
  through a constructor). Not edited here: the file is the mcp lane's.
- Effects ledger log: `exec/node.rs` logged "effects ledger: recorded <key>" even after `record` failed; it now logs
  "recorded" only on `Ok` and "could not record" only on `Err`.

**Evidence** (`$LEAXER_EVIDENCE_DIR/K6/`, `CUDA_VISIBLE_DEVICES` empty, leaxer.core manifest regenerated locally
for the run and restored afterwards, as in the first gap pass)

- `retry-gap2-ok.txt` — `runtime_demo retry`: run 1 logs "effects ledger: recorded 06425794…" once for
  `n_retry[2]/n_fx`; run 2 "already ran … not repeated".
- `retry-gap2-ledger-fail.txt` — the same with the ledger file replaced by an undeletable directory: run 1 and run 2
  log only "effects ledger: could not record 06425794…: Is a directory (os error 21)", no "recorded" line.

**Deviations**

- `ErrorSummary` gained a pub field, a source break for struct literals in other lanes (lane/mcp stub.rs). The mcp
  lane was asked to add `fix: None`; until it lands, a merge of lane/core into lane/mcp or X1 needs that one-line fix.

**Inbox**: sent to mcp: add `fix: None` to the `ErrorSummary` literal in stub.rs.

**Open items**: as in the K6 gap pass above.


## K7 — engine facade (2026-12-12)

Merged `lane/nodes` (the full leaxer.core manifest the SDXL example needs; this branch only had the skeleton one) and
`lane/workers` (already current).

**Built** (`crates/leaxer-core`, contract section 10 of core-api.md)

- `LocalEngine::start` (own multi-thread tokio runtime, usable inside or outside another runtime), `with_session`,
  `registry()`, `models()`, `runtime()`, `environments()`, `enable_environment`, `scan_models`, `wait_job`, `shutdown`.
  The full `EngineApi` over it: documents (open from path / new / JSON / PNG, save atomically, close, active
  document), the single write path with `doc_changed` events carrying origin and label, undo / redo with origin
  `undo` / `redo`, `set_selection`, validate (document, inline graph, recipe), run / cancel / job_status / outputs,
  node search and describe, models, recipes, approvals, event fan-out (one bounded queue per subscriber).
- Config layering (`config.rs`): defaults → user file → dev file → environment; unparsable file is an error; new keys
  for worker RAM/VRAM budgets, cache sizes and the recovery interval; `Config::load_from(&Layers)` also returns which
  layers took part.
- Seed store: `<data>/seed-state.json` (`JsonSeedState`) handed to the runtime; `Runtime::environments()` /
  `impl_hashes()` are read at each job's compile (so they are current at the head of the queue).
- Approvals (`remembered.rs`, `policy.rs`, `local/approve.rs`): remembered entries per (kind, blake3 of subject) read
  from `<data>/approvals.json` on every check; headless: CLI grants of the requesting run (run and request must both
  be origin cli), everything else denied with an explanation (and a note when a grant was ignored for its origin);
  the app engine queues requests (`pending_approvals`, `resolve_approval`, "remember" written only there).
  `run` asks for side effects (when `approve_effects`), pickle model files and environment builds before queueing;
  an approved build lets environments download while the job is unfinished.
- Recovery autosave (`local/recovery.rs`), recipes folder + watcher (`local/recipes.rs`), `apply_failure_fix`,
  credential facade (`credentials.rs`, keyring with the Secret Service backend; Windows and macOS backends compiled in
  by feature for H6).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K7/`, `cargo run -p leaxer-core --example drive -- <scenario>`, `CUDA_VISIBLE_DEVICES`
empty; `all.txt` is one run of every scenario on the final commit)

- `config.txt` — layers shown with a hand-made user file, dev file and environment (which one won per key), a broken
  file is an error, and this machine's layers.
- `sdxl.txt` — the SDXL example opened with its models missing: 8 diagnostics (4 `model.missing`, 3 `node.unknown`,
  1 `type.unbound`), a run refused before queueing with the diagnostics; again with this machine's model roots (92
  files indexed; the example's placeholder names are still missing). The 3 unknown nodes (`LoadLoRA` x2,
  `FaceDetailer`) are not declared by the nodes lane's manifests yet.
- `docs.txt` — UI, agent and CLI edits, stale base revision refused, no-op sends no event, agent selection, undo/redo
  events, atomic save.
- `run.txt` + `run-output.png` — a primitives graph compiled and run (Rust node), then a diagnostic-worker graph:
  worker start events, outputs with a PNG (looked at: the diagnostic noise tensor, 192x192), second run cached, a
  count-2 batch whose increment seeds advance 43 → 44 with the seed store printed.
- `oom.txt` — out of memory in mode `gpu`: `ErrorSummary.fix` offered, applied to the open document through
  `apply_failure_fix` (revision 1, `doc_changed`), the next run succeeds.
- `recovery.txt` — autosave file written 1 s after an edit, a simulated crash (engine dropped), recovery listed and
  restored in a new engine (dirty), saving removes the file.
- `recipes.txt` — folder watched: `recipes_changed` on add and on removal; only the published recipe is listed; an
  unparsable file is skipped with a warning.
- `approvals.txt` — headless denial with the explanation; the app engine queue, approved with remember, written to
  approvals.json; the headless engine honours it for that file only; CLI grant approved, MCP-origin grant denied (with
  the note that it was ignored), a CLI grant naming another file denied; the same policy through real runs: a
  side-effect node denied without a grant and with an MCP grant, approved and run with `--approve side_effect`
  (ledger entry recorded); an unbuilt environment refused without a CLI grant (build not started).
- `keychain.txt` — store, read back (verified, not printed), delete, read after delete, delete again, invalid name
  refused, on the local Secret Service.

**Deviations / decisions**

- A published recipe is one with `meta.recipe.publish`; `list_recipes` returns only those (the MCP contract says the
  engine lists published recipes).
- Every job of a batch compiles with `run_index` 0 (the engine commits seeds at compile; see core-api.md §10). The
  K4 note "(+ run_index)" holds for a batch compiled at once.
- `request_approval_with(req, consent)` is public so IPC and examples can pass the requesting run's consent; the trait
  method looks it up through `details.job`.
- Documents opened from a PNG get a new id (a restore is a new document).

**Inbox**: no requests addressed to the core lane since the K6 gap pass. Remaining W3/W4 information notes are used:
`WorkerPool::ensure` through the engine, `EnvError::DownloadRequired` avoided by asking `sync_environment` first,
the disabled state refused with the re-enable path (`enable_environment`), RAM/VRAM budgets forwarded from config.

**Open items**

- A real pickle model through a run was not exercised (no pickle file feeds the diagnostic graphs); the
  `load_unsafe_model` policy is shown through `request_approval` and the run path asks for it by the same code
  (`approve_plan`).
- The compiler item from the K6 notes (a whole-type variable fed only by a constant) is still open in K4's code.
- Plugin changes after start are not hot-reloaded (the node registry is immutable inside the runtime); a restart
  picks them up.
- `lane/mcp`'s stub needs `fix: None` in its `ErrorSummary` literal (request already sent).

## K8 — inbox package: node colour/lock/dissolve, tabs, portable workflows, control/media seams (2026-12-12)

Merged `lane/nodes` (LoadLoRA and the N4/N5 core nodes). `lane/nodes-image` conflicts with `lane/nodes` in the
nodes lane's files, so it was not merged; its FaceDetailer was checked from a scratch copy of its plugin folders.

**Built**

- `leaxer-graph` (8b6c18a): `NodeLayout.locked`; ops `set_node_color` (label token or `#RRGGBB`, `is_node_color`),
  `set_node_locked`, `dissolve_nodes`; `EditError::Locked` / `InvalidColor`; a locked node refuses move, remove,
  dissolve and a moving `set_node_layout` (undo/redo replay unchecked); coalesced setters on one target replace their
  value; `ChangeSet.links_added` / `links_removed`; `migrate_layout` moves the app's interim `meta.locked_nodes` into
  the layout at `Session::new`; group interface ports named after the ports they feed.
- Portable workflows (7f96636): `FileRef::{portable_path, is_portable, is_absolute_anywhere, resolve_in}`;
  `leaxer_graph::files` (`file_sites`, `rewrite_ops`, `rewrite_in_place`); `local/portable.rs` (save collects inputs
  into `inputs/<sha prefix>/<name>`, `file.missing` with a Locate fix, `file.hash_changed`, `locate_input`);
  `bundle.rs` + `local/bundle.rs` (zip or folder export/import, safe unpacking); `EngineApi` close_document,
  set_active_document, locate_file, export_workflow, import_workflow (default bodies); relative bank files now resolve
  against the document folder in runs; the engine resolves backslash paths.
- `leaxer-registry` (dc77596): ControlNet / IP-Adapter / CLIP vision / Depth Anything rules, `.onnx` format, annotator
  folder and name subtypes, DETECT_VERSION 5.
- `leaxer-types` (b755245): `WidgetHint::{Video, Audio, TextFile}`, `WidgetHint::default_for`, `NodeSpec.view`
  (`NodeView::Compare`), registry check of view ports.
- `[media] ffmpeg / ffprobe` (25fd068): `Config.media`, forwarded to workers via `extra_env`.
- `leaxer-engine` / `leaxer-std` (909e93b): concrete output mime and metadata, `OutputRecord.meta`,
  `RunEvent::NodeOutputs`; `PreviewText`, `PreviewAny`; `RustCtx::new` with `temp_dir` and `describe`.
- (6649a92) plugin subgraph node inputs whose bound ports may stay unset are optional; `resolve_spec`;
  `describe_node` serves subgraph nodes.

**Evidence** (`$LEAXER_EVIDENCE_DIR/K8/`, CPU only, `CUDA_VISIBLE_DEVICES` empty)

- `layout.txt` — `cargo run -p leaxer-graph --example layout_demo`: colour scrub = one history entry, invalid colour
  refused, lock refuses move/delete/dissolve/reposition, rename allowed, dissolve lists links added/removed, undo equals
  the document before, legacy `meta.locked_nodes` migrated (dirty), group ports `clip` / `conditioning`, op JSON.
- `tabs.txt` — `drive tabs`: three documents, independent undo, active switching, reopen returns the open tab, close.
- `portable.txt` — `drive portable`: absolute, backslash and Windows-absolute inputs saved relative with sha256 (the
  outside file copied into the store), `file.missing`, fix offered from the store, Locate, the folder moved and reopened
  clean, `file.hash_changed`.
- `bundle.txt` — `drive bundle`: zip and folder export (deduplicated inputs), zip opened through open_document and
  re-imported next to the first, folder bundle opened in place, a `../` entry refused before writing, export with a
  missing input refused, no partial zip left.
- `scan-control.txt` — `scan --no-hash --root <extra root>`: all 18 files classified (controlnet sdxl / sdxl_union /
  flux_xlabs / flux_diffusers, ipadapter sdxl_base / sdxl_plus / flux_xlabs, clip_vision vit_h / vit_l, annotators);
  `scan-all-roots.txt` — every root, no change in the existing kinds (four files fewer than K3: removed from the roots).
- `views.txt` — `cargo run -p leaxer-registry --example views_demo`: default widget per type, the three media widgets,
  a compare view round trip, a bad view dropped with a warning, an unknown view read as absent.
- `previews.txt` + `previews-save.png` — `drive previews`: PreviewText / PreviewAny files (looked at: the text, a List
  summary, a 70 000-char string truncated at 64 KiB), `node_outputs` events on the run and on cache hits, a worker Image
  summarised by its metadata (batch 1, 64x64x3) while SavePng writes the diagnostic noise PNG (looked at).
- `media-env.txt` — the environment of a live worker started with a dev config carrying `[media]`: `LEAXER_FFMPEG` and
  `LEAXER_FFPROBE` present (not set in the host environment).
- `subgraph.txt` — `drive subgraph` with `LEAXER_DRIVE_PLUGINS` pointing at scratch copies of lane/nodes-image's plugin
  folders: FaceDetailer's spec (sam, negative optional), validated and compiled with and without them (inlined nodes,
  implicit Map region).
- `all.txt` — every drive scenario in one run on the final code (config shows `[media]` and the worker env).

**Deviations / decisions**

- A node without a layout that gets a colour or lock gets a layout at the origin (its inverse removes it).
- Saved documents keep inputs inside the document folder at their relative path; everything else goes to the
  content-addressed store `inputs/<16 hex>/<name>`. A missing absolute input is saved as `inputs/<name>` with its hash.
- Annotator subtypes for never-parsed files come from the file name; the standard lineart pickles get none
  (control lane told).
- `OutputRecord.meta` and `RunEvent::NodeOutputs` break struct literals / exhaustive matches in other lanes (listed in
  the mcp, app, app-panels and app-media inboxes).
- Build hazard: the shared target directory served stale workspace crates from other worktrees three times; builds here
  touch every `crates/**/*.rs` first (integration told).

**Inbox**: every open core entry handled and marked (DONE with commits; N8 item 1: design done, the hint waits on the
workers lane's `ExecHints.approved_models`). Sent: mcp (bundle CLI, forwarding the new EngineApi methods, two source
breaks), app (lock/colour/dissolve/tabs/export/locate APIs), app-panels and app-media (source breaks, media data),
workers (approved_models; SDK fields landed; ffmpeg env done in core), control, nodes-image, media, integration.

**Open items**

- `ExecHints.approved_models` (workers) before the engine can pass approved pickle files to workers.
- Node search (`search_nodes`) does not list plugin subgraph nodes yet (describe_node does).
- Not exercised: a real ffmpeg run (no media plugin on this branch) and a real control model load (GPU lanes).

## K8 gap pass — pattern-typed file mime, finished manifest in PNGs (2026-12-12)

**Built** (11d02a5)

- `leaxer-engine` outputs.rs: `file_mime` = `FileValue.meta.mime`, then a concrete type (the value's own, then the
  port's), then `by_extension` (png, jpg/jpeg, webp, gif, mp4, webm, wav, flac, mp3, only inside the declared family;
  `*/*` accepts all), else `application/octet-stream`. This is the cli-light 7bba38f fallback, placed after the
  meta step: no worker sends file meta and a worker value's own type is the declared pattern, so 909e93b had turned
  core `SaveImage` (`List<File<image/*>>`) records into octet-stream. Rust-node files use the same function.
- PNG embedding moved from `record` to `finish`: every fresh PNG output gets the finished manifest (outputs, total
  time, cache counts) and the graph, replacing SaveImage's provisional chunks; fresh PNGs are listed in the embedded copy
  with an empty `sha256` (a file cannot hold its own hash), sidecars and the job manifest have every hash taken after
  embedding; `OutputRecord.bytes` follows the rewritten file in `job_finished` (`node_outputs` keeps the size at
  node end). core-api.md §9 and graph-format.md §5 updated.
- `drive saveimage`: diag TensorSource → core SaveImage png and webp (CPU, no model).

**Evidence** (`$LEAXER_EVIDENCE_DIR/K8/`, `CUDA_VISIBLE_DEVICES` empty)

- `saveimage-mime.txt` — `drive saveimage`: records `image/png` 96x96 and `image/webp`; the embedded
  `leaxer.manifest` has total_ms 2117 and both outputs (webp hash, PNG hash empty); sidecar hashes equal
  `sha256sum` of the files on disk; leaxer.graph embedded.
- `saveimage-mime.png` — that PNG (looked at: the 96x96 diagnostic noise).
- `saveimage-mime-before.txt` — the same scenario built with the previous outputs.rs: both records
  `application/octet-stream`, no dimensions, and SaveImage's embedded manifest with total_ms 0 and outputs [].
- `previews.txt` — re-run on the fix: diag SavePng (concrete `File<image/png>`) still `image/png` 64x64, Preview
  files unchanged.

**Inbox**: X0-cli "pattern-typed file outputs carried mime image/*" DONE in 11d02a5, including its "Also seen" part.

**Open items**: none for these gaps.

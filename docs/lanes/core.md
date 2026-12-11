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

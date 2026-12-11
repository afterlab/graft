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

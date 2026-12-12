# Afterlab Graft prototype — build plan

Binding inputs: [REQUIREMENTS.md](REQUIREMENTS.md) ("R§n") and the contracts in
[contracts/](contracts/README.md). Scope decisions folded in: FLUX.1 (dev and schnell, quantised, with
offloading) is in the prototype; there are no LLM or remote-API nodes.

Everything below ships together: five lanes build in parallel, the integration packages (X1a to X10) merge them, add the owner
decisions made after the first plan and validate the whole loop on real models, and the result lands once.

## 1. Design choice

Three design proposals were written as working notes ([design/](design/)). This plan adopts the
**contracts-first** proposal as the base (its contracts were the most complete and precise) and grafts:

| Graft | From | Where |
|---|---|---|
| Each lane opens with the package that retires its biggest risk, with a pre-designed fallback that changes one module | risk-first | §4 (packages marked ◆) |
| Canvas zoom by rem inside a small element that wraps request_layout, prepaint and paint (gpui-kit's Root resets rem every frame); node geometry computed from tokens, never read back from layout; wires batched into one path per colour; previews released with `drop_image` | risk-first | A2, A5 |
| Cache keys include an implementation hash (plugin version + host-computed source hash + environment lock hash); disk cache stores tensors bit-exact | risk-first | contracts/core-api.md §6, K4, K6 |
| Decoder-only VAEs of both kinds, capability `encoder` checked at compile time; non-SDXL files in checkpoint folders classified unsupported | risk-first, UX-first | contracts/types.md §6, K3, N4 |
| LoRA as a weight-patch engine (merge with backups, side path on quantised weights), key maps traced from diffusers' converters | risk-first, contracts-first | N5 |
| GPU work and off-screen captures serialised with shared lock files; evidence kept outside the worktrees | risk-first | §3 |
| Token values and socket hues (familiar to node-graph users), motion `None` for direct manipulation | UX-first | contracts/design-tokens.md, A1 |
| `ChangeSet` in every edit result, selection restored by undo, `Connectable` ranking for snapping, `insert_on_link`, recovery autosave, diagnostics carrying a one-click `fix` | UX-first | contracts/core-api.md, K2, A3, A4 |
| Viewer compare with manifest diff, per-node timeline in the queue, model-browser badges with the matched rule | UX-first | A5, A6, A7 |

Conflicts resolved:

| Question | Decision | Why |
|---|---|---|
| Crate split | contracts-first split, regrouped so each lane owns whole crates (§3) | lanes build in separate worktrees and merge without conflicts |
| Where tokens live | a toolkit-free `graft-tokens` crate (plain data) + one adapter module in the UI | single source per R§8; a toolkit switch touches only the drawing layer (R§4) |
| SDK and worker runtime | two packages: `graft-sdk` (declarations, value classes, the `Context` interface; no dependencies) and `graft-worker` (the process) | plugins depend only on the light SDK; the runtime can change without touching plugins |
| Level-of-detail bands | three (full widgets ≥ 0.6, compact painted ≥ 0.3, silhouettes below) | two proposals agreed; fewer bands, fewer transitions to polish |
| Enum port type | none: `String` + `choices` + `select` widget | keeps the R§5 type list; choices already constrain values |
| Colour, curve and mask-painter values | `String` (`#RRGGBBAA`, curve JSON) and `File<image/png>` | no new types; widgets carry the meaning |
| Manifest hash | sha256 in Python (computed at build and at worker start); cache freshness uses the host's own source-tree hash | the host never needs Python to judge cache validity |
| Detection nodes | separate `graft.detect` plugin in the same environment group, holding Detect, SamSegment, SplitDetections, the detections opaque type and FaceDetailer, with `requires: {graft.core}` | ultralytics is AGPL-3.0 and its files are pickles; the core pack stays clean and never depends on detection |
| Rust toolchain | pinned to 1.100.1 in `rust-toolchain.toml` | gpui-kit 0.13 requires Rust ≥ 1.100 (the GPUI it pins uses recently stabilised library APIs) |

## 2. Architecture overview

```
              ┌──────────── graft (one binary: GUI | run | validate | mcp | nodes | models | env | graph)
              │
   graft-ui (gpui-kit) ─┐      graft-mcp (rmcp, stdio) ──┐      graft-ipc (socket / named pipe)
   graft-tokens         │                                 │            │
                         └──────────────► graft-core: EngineApi ◄──────┘   (LocalEngine | IpcEngine)
                                              │  documents, sessions, config, approvals, events
                     ┌────────────────────────┼───────────────────────────┐
              graft-graph            graft-compile                graft-engine
              doc, edit ops,          types → plan, seeds,          queue, scheduler, executor,
              undo, selection,        folding, cache keys           caches, outputs, manifests
              validation                  │                              │
              graft-types ◄──────────────┴── graft-std (Rust nodes)    │
              graft-registry (plugins, models)                   graft-workers ── graft-protocol
                                                                    │ uv envs, supervisor, shm
                                                    ════════════ stdio frames (msgpack) ════════════
                                                    python: graft_worker (process) + graft (SDK)
                                                            plugins: graft.core, graft.detect
```

- The core library owns the graph; UI, CLI and MCP change it only through edit transactions.
- Primitive and control nodes run in Rust; model nodes run in one supervised Python worker per
  environment; GPU chains stay in that worker; tensors stay where they were produced.
- Model values are descriptors (file hashes + options + patch stack), so they are cacheable, survive
  worker restarts and never mutate.
- `graft mcp` attaches to the running app through a user-only local socket / named pipe, or runs the
  same core headless.

Skeleton status (this commit set): the Cargo workspace builds with every crate and the public
signatures from the contracts (bodies `todo!()` where a lane implements them); the default command
calls gpui-kit's `open_window` (compiled; its first launch and screenshots are A1's evidence); the schemas under `protocol/` are generated from the Rust types; the Python SDK
writes a manifest that parses with the Rust types (`cargo xtask check-manifest`); both contract
examples parse with the Rust graph types (`cargo xtask check-graph`); the Python projects are uv
projects with lockfiles; both plugin manifests (`graft.core`, `graft.detect`) are committed.

## 3. Lanes, ownership and workflow

| Lane | Owns (exclusively) | GPU |
|---|---|---|
| **core** | `crates/graft-types`, `graft-graph`, `graft-compile`, `graft-std`, `graft-registry`, `graft-engine`, `graft-core`; contracts `types.md`, `graph-format.md`, `core-api.md`, `plugin-manifest.md` (its code is `graft-types/src/spec.rs`), `std-nodes.md`; generated `protocol/graph.schema.json`, `protocol/edit-transaction.schema.json`, `protocol/plugin-manifest.schema.json` (`cargo xtask schema core`); `docs/lanes/core.md` | no |
| **workers** | `crates/graft-protocol`, `crates/graft-workers`, `python/graft-sdk`, `python/graft-worker`, generated `protocol/worker.schema.json` (`cargo xtask schema workers`), `xtask/` except `xtask/src/tokens.rs`; contracts `worker-protocol.md`, `python-sdk.md`; `docs/lanes/workers.md` | no |
| **nodes** | `python/plugins/` (`graft-core`, `graft-detect`), `examples/`; contracts `node-catalog.md`, `contracts/examples/`; `docs/lanes/nodes.md` | **yes, the only lane** |
| **app** | `crates/graft-tokens`, `crates/graft-ui` (incl. `examples/`), `assets/`, `xtask/src/tokens.rs` (`cargo xtask check-tokens`); contract `design-tokens.md`; `docs/lanes/app.md` | no |
| **mcp** | `crates/graft-ipc`, `crates/graft-mcp`, `crates/graft` (binary); contract `mcp-cli.md`; `docs/lanes/mcp.md` | no |
| integration | root `Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`, `.gitignore`, `.cargo/`, `docs/PLAN.md`, `docs/contracts/README.md` | yes, after the lanes |

Contract ownership follows code ownership: the lane that owns a type owns the contract that describes it
and the schema generated from it, and regenerates that schema (`cargo xtask schema core|workers`) in the
commit that changes the type. X1 runs `cargo xtask schema all` and commits any drift.

Workflow:

- **Local handoff.** Machine facts (model roots and which files exist, the screenshot procedure and its
  fallback, GPU and service rules, design-token sources) live in one untracked handoff file outside every
  worktree. The coordinator writes it before the lanes start and passes its path in every package
  prompt; each agent reads it after this plan. Nothing from it is ever copied into tracked files.
- **Shared locations.** Lanes run in separate worktrees, so every shared path is absolute and comes from
  the environment the handoff sets up: `GRAFT_DEV_CONFIG` (the development config layer with the
  read-only model roots), `GRAFT_GPU_LOCK`, `GRAFT_DISPLAY_LOCK`, `GRAFT_EVIDENCE_DIR`,
  `GRAFT_SCRATCH_DIR`, `GRAFT_INBOX`, and per lane `GRAFT_DATA_DIR` / `GRAFT_OUTPUT_DIR` (so engines
  started by different lanes never share a lock, socket or queue). The repo-relative `.graft-dev/` is
  only a fallback for a single checkout.
- Each lane works on branch `lane/<name>` in its own git worktree, created from the skeleton commit
  on `main`. Packages run strictly in the listed order, one fresh agent per package; agents hand off
  through commits, the lane notes file and the lane inbox, never through conversation context.
- Each package agent starts by reading this plan, the handoff, its lane inbox
  (`$GRAFT_INBOX/<lane>.md`), the contracts its package names, its lane notes and the commits since the
  last package. It ends by appending to `docs/lanes/<lane>.md`: what was built, where the evidence is,
  deviations from the contracts, the inbox requests it handled or rejected (with reasons), and open items.
- **Cross-lane inputs.** When a package's "Needs" names another lane's package, the agent first merges
  that lane's branch (`git merge --no-edit lane/<other>`). Directories are disjoint, so the only
  possible conflict is `Cargo.lock`: take either side and let `cargo build` regenerate it.
- **Never edit another lane's files.** A needed change in another lane's files is appended as a request
  to the owning lane's inbox, `$GRAFT_INBOX/<owning lane>.md` (the one cross-lane write allowed:
  what, why, which package needs it). The owning lane's next package handles it first; the coordinator
  checks the inboxes between packages and X1 handles whatever is left. Requests are untracked but follow
  the same privacy rule as tracked files.
- **Dependencies.** New third-party Rust crates go into the lane's own crate `Cargo.toml` with an
  explicit version (the root `[workspace.dependencies]` is integration-owned). Python dependencies go
  into the lane's own `pyproject.toml` and `uv.lock`.
- **Contract changes** are allowed only in contracts the lane owns, in the same commit as the matching
  Rust/Python type change and regenerated schema, and are called out in the lane notes. A manifest field
  added in `spec.rs` (core) that the SDK must emit is an inbox request to workers.
- **Evidence, not test suites.** No test suites, typecheck sweeps or benchmarks. Each package builds
  and runs the real thing and looks at the real output (images, screenshots, CLI/MCP transcripts),
  stored under `$GRAFT_EVIDENCE_DIR/<package>/` (outside the worktrees, so it survives their removal)
  with a one-line note per artefact in the lane notes. Dev examples (`crates/*/examples/*.rs`,
  `tools/*.py`) that print or render output are fine; assertion-based tests are not.
- **GPU.** Only the nodes lane (and the integration package) runs models. Every GPU command is wrapped
  in `flock "$GRAFT_GPU_LOCK" <command>`. Every other lane runs with `CUDA_VISIBLE_DEVICES=` (empty), so
  torch workers spawned by K6, W2–W4, A5 or M3 run on the CPU and never create a CUDA context on the
  shared GPU; their worker evidence uses the CPU diagnostic nodes.
- **UI screenshots** come from the real app window on an off-screen compositor output at the target
  logical width (≈2000 and ≈900 px) and scale factor (1.0 and 1.5), one GUI at a time: every launch and
  capture (app lane, the mcp lane's handover checks, X1) runs under `flock "$GRAFT_DISPLAY_LOCK"`. The
  capture procedure is in the handoff; if the off-screen output cannot be created the agent reports it
  and never falls back to visible displays.
- **Local config.** Model roots, plugin dirs and output dirs come from `$GRAFT_DEV_CONFIG` (else
  `.graft-dev/config.toml`) or `GRAFT_MODEL_DIRS` / `GRAFT_DATA_DIR` / `GRAFT_OUTPUT_DIR`; model
  folders are read-only. Large scratch files (converted weights, synthetic LoRAs) go to
  `$GRAFT_SCRATCH_DIR`, never into the repo. Docs and examples use placeholders.
- **Commits.** Conventional Commits with the crate or package as scope, small and coherent, files
  under 700 lines. The local privacy guard runs on every commit; never bypass it (no `--no-verify`) —
  remove the content instead. No pushing; there is no remote.

## 4. Work packages

Columns: **Owns** (files/dirs the package may create or change, inside its lane), **Needs** (packages
whose commits it relies on), **Evidence** (real output the agent produces and looks at), **Size**
(changed lines, modest), **Model**. Sonnet is the default; Opus only where correctness depends on
subtle typing, concurrency, numerics or a novel GPUI element. ◆ = the lane's risk-retiring package;
dependent packages start only after its evidence was reviewed.

### Lane core (Rust)

| ID | Package | Owns | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|---|
| K1 ◆ | Types and documents: `assignable`/`substitute` with ancestor-chain arch binding, coercions, implicit-map detection, bounded whole-type variables (`one_of`), `Connectable`; arch registry; `GraphDoc` new/id generation/scope helpers; canonical msgpack encoding | `graft-types`, `graft-graph/src/doc.rs`, `graft-compile/src/key.rs` | skeleton | `types_demo` example prints an assignability table (sdxl↔flux1 refused, flux1.dev↔flux1 chains, Int→Float, List→T maps, `Bool` into `Compare` refused by its bound); both contract examples (incl. the `banks` section) load → save with no semantic diff | 1,100 | Opus |
| K2 | Sessions and edits: every `EditOp` with inverse, chained ids, `StaleRevision`, coalescing, selection with undo restore and `set_selection`, `ChangeSet`, validation + diagnostic codes (incl. `interface.type`, `effect.in_accept`), declarative migrations, fragments/paste, collapse/expand subgraph | `graft-graph` | K1 | `edit_demo` builds the SDXL contract example from an empty document in one agent-style transaction, prints change sets; undo-all equals empty, redo-all equals built; one slider scrub = one history entry; an agent-style `set_selection` printed; an `Image` interface input refused with `interface.type` | 2,200 | Sonnet |
| K3 | Registry: plugin discovery, version resolution, search (`accepts`/`produces`), source-tree hash and impl hash; model roots (comfy/flat layouts), safetensors + GGUF header readers, detection table with capabilities and `unsupported`, SHA-256 cache by (path, size, mtime), persisted index, folder watcher | `graft-registry` | K1 | `scan` example over the configured model roots: every file with kind/arch/prediction/dtype/capabilities/rule; any non-SDXL file in a checkpoint folder listed unsupported; encoder presence per VAE; second run reuses hashes (timing printed) | 1,500 | Sonnet |
| K4 | Compiler: resolve, overrides, inline, modes, type check + capability check, implicit-map lifting/fusion, regions, seeds + `SeedState`, `arch_defaults` resolution of `auto` constants, folding hook, pruning incl. lazy ports, cache keys with impl hash, placement | `graft-compile` | K2, K3 | `compile_demo` compiles both contract examples against the generated manifests (fixture manifest from node-catalog.md for nodes not yet declared, under `graft-compile/examples/fixtures/`) and prints plans; editing one constant changes only downstream keys; moving a node changes none; `TextEncodeFlux.max_length = auto` resolves to 256 with a schnell model and 512 with dev in the printed plan | 2,000 | Opus |
| K5 | Rust nodes: every `graft.std` primitive per `std-nodes.md` incl. the wildcard engine (document `banks` first, then bank folders; ChaCha8, multi-line entries, recursion), RandomChoice with `bank` and `bank_file`, templates, switch (lazy), math, bounded compare, lists; `graft.flow` specs (`ports_from`); `Folder` | `graft-std` | K4 | a primitives-only graph compiled and folded for five seeds, outputs printed; bank expansions with multi-line entries from the document's `banks` section and from a folder | 1,300 | Sonnet |
| K6 | Runtime: queue, executor actor with Map/Loop/If/Retry regions, run-queue scoring, GPU lease, `TrimVram`/`Prefetch`, memory LRU + bit-exact disk cache, outputs, manifests + sidecars, PNG iTXt reader, effects ledger with effect nodes in Retry bodies held until `accept`, one OOM retry, run events | `graft-engine` | K5, W3, W4 | `runtime_demo` with diagnostic worker nodes: run twice (second run all cached, identical output hash); cancel mid-task; kill the worker mid-run → clean failure, next run restarts it; a mapped two-"model set" graph shows one swap in the log; a Retry graph with a diagnostic effect node runs the effect only for the accepted attempt (ledger printed); all on CPU (`CUDA_VISIBLE_DEVICES=`) | 2,500 | Opus |
| K7 | Engine facade: `LocalEngine` (documents, sessions, `EngineApi`, sync accessors), config layering, seed-state store, recovery autosave, `set_selection`, approvals (queue in the app; remembered approvals per kind + subject hash honoured by every engine; CLI grants from `RunRequest.approvals` with origin `cli`; everything else denied headless, [mcp-cli.md §2](contracts/mcp-cli.md)), recipes folder + watcher, event fan-out, credential-store facade over the OS keychain (no prototype node uses it; documents never hold secrets) | `graft-core` | K6 | `drive` example transcript: open the SDXL example with models missing (diagnostics), run a primitives graph and a diagnostic-worker graph with events printed, recovery file written; approvals on a headless engine: a `load_unsafe_model` request denied with the explanation, approved after a remembered entry is written, approved by a CLI-origin grant, still denied for an MCP-origin grant; keychain round trip through the credential facade on the local Secret Service (store, read back, delete a dummy secret; where no Secret Service runs, the clear error is the evidence) | 1,500 | Sonnet |

### Lane workers (Rust + Python)

| ID | Package | Owns | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|---|
| W1 | Protocol codegen and SDK completion: `cargo xtask python-protocol` → `_protocol.py`; SDK opaque registry, manifest build/check polish; Rust↔Python frame round trip | `graft-protocol`, `xtask` (not `tokens.rs`), `python/graft-sdk`, `protocol/worker.schema.json` | skeleton | generated files committed (`cargo xtask schema workers`); a Rust example writes Hello/Execute/Result frames, Python decodes and re-encodes them, Rust decodes and prints them equal | 900 | Sonnet |
| W2 | Python worker runtime: fd protection, reader thread + executor, Hello/Init/Ready/Execute/Cancel/Ping/Shutdown, plugin import by path + manifest-hash refusal, value store, `Context` (progress/preview throttles, cancel, CPU noise, sink), error mapping, built-in `graft.diag` nodes (sleep, echo, print spam from Python and C, crash, hang, progress + preview emitter, fake model load), `run_node` fake host | `python/graft-worker` | W1 | `run_node` transcripts for each diag node; preview frames written as PNG by the fake host; stdout spam leaves frames intact; stale manifest refused; noise: SHA-256 of `ctx.noise(seed, (4, 4, 128, 128))` printed on two runs, and item 2 alone (`start_index=2`) equal to slice 2 of the batch | 1,600 | Sonnet |
| W3 ◆ | Supervisor and environments: uv discovery, managed Python 3.13, group planning, generated environment project, `uv lock` + `uv sync --frozen`, short paths, environment lock; `WorkerPool`: spawn (pdeathsig / Job Object), handshake, framed IO, routing, ping, cancel → kill after grace, crash → fail tasks + backoff + disable, idle shutdown, stderr ring; antivirus-tolerant first start with progress (slow first imports and environment scans reported as start-up activity on `worker_state`, never as handshake timeouts) | `graft-workers` (env, pool) | W2 | transcripts (CPU only): kill -9 mid-task → job-level failure with last stderr lines, next task restarts the worker; cancel acknowledged within one step; hang → kill after grace; idle shutdown; print spam with intact frames; environment created from the core pack lock; a diag plugin with a deliberately slow import shown as start-up progress, not a timeout | 2,200 | Opus |
| W4 | Transfer and model manager: shm segments (POSIX + Windows file mappings) with the ownership handshake and pooling, chunked/file fallback, tensor bundles, opaque values, Export/Import both directions; Python `ModelManager` (tiers gpu/cpu/mmap, pinning, LRU, `use()`, memory-mode framework + group-offload hook, OOM capture, `model_state`) | `graft-workers/src/shm.rs` + transfer, `python/graft-worker` | W3 | a 4096² float image exported via shm and via chunked with equal SHA-256 on both sides and timings; no segments left behind; a CPU demo under a RAM budget logs tier moves and pin protection (GPU behaviour is shown in N6) | 1,800 | Sonnet |

### Lane nodes (Python, GPU)

| ID | Package | Owns | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|---|
| N1 ◆ | SDXL parity gate (standalone scripts in `graft-core/tools/`, no SDK): vendored SDXL/CLIP-L/CLIP-G/VAE configs + tokenizers with licences; single read + split + diffusers converters + meta init/assign; eps / v / v-ztsnr denoisers; euler, dpmpp_2m + karras, dpmpp_2m_sde; CPU noise; weighting + BREAK + clip skip; decoder-only VAE decode (both kinds); a LoCon applied via the traced key map | `python/plugins/graft-core` (`configs/`, `loading/`, `tools/`) | skeleton | self-consistency gate, no outside references needed: σ tables and timesteps printed against the formulas and against diffusers' scheduler tables for the same config (eps σ_max ≈ 14.61, ztsnr σ_max ≈ 4.5e3); image grid of an eps and a v-pred/ztsnr checkpoint × three samplers with fixed seeds; the same seed twice gives identical latents (hash printed); euler at twice the steps converges to the dpmpp_2m image; LoRA mapping report with 0 unmatched keys. The ComfyUI comparison is H2 (also run here when the coordinator supplies owner-approved reference PNGs before N1 starts) | 1,400 | Opus |
| N2 ◆ | FLUX gate (standalone scripts): vendored dev/schnell transformer, AE, CLIP-L and T5 configs + tokenizers; transformer fp8 (fp8 norms/biases upcast) and GGUF Q8_0 / Q4_K_S; bf16 and fp8 e5m2 through `tools/convert_flux.py`, which writes those conversions of a local transformer into `$GRAFT_SCRATCH_DIR` (never the repo or a model root); T5 fp16 / fp8 / GGUF kept quantised, GGUF through the llama.cpp→Hugging Face key map (node-catalog §4.6); AE decode; flow Euler with resolution-dependent shift; dev with guidance; schnell in 4 steps | `graft-core` (`flux/`, `configs/`, `tools/`) | N1 | image grid per weight variant (fp8 e4m3fn, GGUF Q8_0, GGUF Q4_K_S, converted bf16 and e5m2) with resident VRAM and step time printed; T5 GGUF: 0 GGUF tensors without a target and 0 unfilled encoder parameters, and its encoder output compared with fp16 T5 on the same prompt (cosine similarity and max abs difference printed) | 1,400 | Opus |
| N3 | Sampling library on the SDK: all 8 samplers × 6 schedulers, eps / v / ztsnr / flow, CFG + rescale, entry averaging, inpaint blending, advanced slicing, previews (fit tool + shipped SDXL and FLUX matrices); nodes Sampler, SamplerAdvanced, SetFlowShift | `graft-core` (`sampling/`) | N2, W2 | sampler × scheduler grids for eps and v/ztsnr, and flow grids (FLUX schnell fp8: euler, euler_ancestral × simple, beta, normal); preview frames next to finals; two chained advanced samplers equal one full run; noise: the same seed gives an identical noise hash on CPU and after the move to CUDA, and a cache-off re-run with a deterministic sampler gives an identical final latent hash | 1,800 | Opus |
| N4 | SDXL loaders, conditioning, latents: LoadCheckpoint (prediction detection), LoadVAE (both decoder-only kinds, FLUX AE), ClipSetLastLayer, TextEncodeSDXL (both encoders, size/crop, comfy/a1111 weighting, BREAK, chunks), Combine/Concat, EmptyLatent presets, LatentUpscale, VAE encode/decode (tiled), SetLatentNoiseMask, LatentBatch; manifest regenerated | `graft-core` (`sdxl/`, `conditioning/`, `latent/`) | N3 | hires-fix chain through `run_node`; BREAK and weighting comparisons; clip skip pair (`ClipSetLastLayer` −1 vs −2, same seed); `cargo xtask check-manifest` output | 1,600 | Sonnet |
| N5 | LoRA engine: kohya, LoCon (+Tucker), LoHa, LoKr, DoRA, full diff; traced SDXL map, TE maps, FLUX kohya (fused qkv split) / XLabs / diffusers; merge with CPU backups vs side path on fp8/GGUF/NF4; stacking; separate model/clip strengths; LoadLoRA. Samples: FLUX LoRAs in each R§7 format (kohya, XLabs, diffusers/ai-toolkit) and a LoHa are synthesised by `tools/make_lora.py` from the documented key layouts into `$GRAFT_SCRATCH_DIR` (one seeded low-rank delta written in every layout) unless the handoff lists real files | `graft-core` (`loras/`, `tools/`) | N4 | strength sweeps 0 / 0.5 / 1 for a kohya, a LoCon and a LoHa SDXL LoRA and a FLUX LoRA on fp8 and GGUF bases; the three FLUX formats carrying the same synthetic delta give the same image at the same strength; two-LoRA stack; mapping reports with 0 unmatched | 1,600 | Opus |
| N6 | FLUX nodes and memory modes: LoadDiffusionModel, LoadFluxTextEncoders, TextEncodeFlux (`max_length` auto/256/512), FluxGuidance, FLUX EmptyLatent presets, pack/unpack + ids, img2img, masked inpaint, NF4 option, memory modes (model offload, sequential/group offload, encoders on CPU) on W4's manager | `graft-core` (`flux/`) | N5, W4 | dev, schnell (4 steps), img2img and inpaint outputs; NF4 (`quantize: nf4`) output with its resident VRAM next to fp8; peak VRAM per memory mode under emulated 8 / 12 / 16 GB caps; the resolved T5 length (512 dev, 256 schnell) printed | 1,400 | Sonnet |
| N7 | Image, upscale, tiled upscale: LoadImage (+mask), SaveImage (PNG iTXt manifest + graph from `sink`), PreviewImage, ImageScale (Lanczos), LoadUpscaleModel + UpscaleWithModel (spandrel, weights-only loading, tiled), ImageCrop, ImageComposite blends, ApplyLUT (.cube), ColorAdjust (+curve), ImageBatch, Batch/List conversions, TiledUpscale with seam modes | `graft-core` (`image/`, `tiled/`) | N4 | 2× tiled upscale crops with seam fix on/off; LUT before/after; PNG chunk dump with `graft.manifest` and `graft.graph` | 1,500 | Sonnet |
| N8 | Detection and detailing: `graft-detect` (its committed `graft-plugin.json` regenerated as the first step; Detect on `ModelFile<detector>` with bbox/segm subtypes, SamSegment, SplitDetections, the `graft.detect.detections` opaque type; weights-only loading else the approval path; `subgraphs/face_detailer.graft.json` for the FaceDetailer subgraph node), core mask primitives MaskGrow/Feather, CropToMask, StitchCrops; both manifests regenerated | `python/plugins/graft-detect`, `graft-core` (`mask/`) | N7 | before/after face detail on a multi-face image; masks visualised | 1,400 | Sonnet |
| N9 | Example graphs: both contract examples plus sdxl-vpred-basic, retry loop (accept when exactly one face is found), FLUX schnell fp8 with sequential offload and T5 on CPU, FLUX dev GGUF Q4_K_S, FLUX inpaint; all ports checked against the generated manifests | `examples/` | N8 | `cargo xtask check-graph` output per example; port/manifest check printout | 600 | Sonnet |

### Lane app (Rust, gpui-kit)

| ID | Package | Owns | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|---|
| A1 | Tokens, theme, shell: theme bridge (all gpui-kit theme colours, fonts, radii, rem), vendored Inter / Geist Mono (OFL) and an icon subset, window with one bottom dock (Queue, Outputs, Log) and a status bar, and no sidebars, actions + keymap with key contexts, `EngineBridge` (events via async-channel), persisted dock layout, breakpoints | `graft-tokens`, `graft-ui` (shell, theme), `assets/` | skeleton | shell screenshots at ≈2000 and ≈900 px × 1.0 and 1.5 | 1,400 | Sonnet |
| A2 ◆ | Canvas gate: `CanvasElement` + a rem-zoom wrapper around request_layout, prepaint and paint, geometry from tokens, grid index, culling, three LOD bands, wires batched per colour, reroutes, frames, real gpui-kit widgets at full LOD, frame-time overlay, synthetic 1,200-node / 1,800-wire fixture | `graft-ui` (canvas) | A1 | screenshots at zoom 0.3 / 0.6 / 1.0 / 1.6 / 2.0 × scale 1.0 / 1.5; typing, focus and slider drag at each zoom; overlay readings while panning the fixture. Fallback if gpui-kit's px paddings distort: Graft-owned rem-only slider, number, toggle, select trigger and seed controls | 2,400 | Opus |
| A3 ◆ | Gestures and editing: one gesture state machine (hit priority widget > port > reroute > node > frame title > canvas; window-level move/up), marquee, multi-select drag, wire drag snapping via `can_connect` (incompatible ports dim), drag a connected input to pick the wire up, drop on empty canvas → filtered palette + auto-connect, insert on link, Esc restores, reroutes, frames, copy/paste/duplicate/delete, undo/redo, add-node palette (fuzzy), context menus, group/ungroup + subgraph tabs | `graft-ui` (canvas interaction, palette) | A2, K2 | end-state screenshot for every gesture in the checklist; one transaction per gesture shown in the history list | 2,200 | Opus |
| A4 | Node content: every widget kind (slider, number, text, prompt with weight highlighting, select, toggle, seed, color, image, mask-painter launch, curve, file, model picker with badges), linked-input display, advanced fold, coalesced `SetInput`; the functions of an inspector live inline (inputs on the node, errors with a fix button and "show in log" on the node, run info in the node hover card, interface editor and Publish Recipe as a dialog in the Graph menu) | `graft-ui` (widgets, interface dialog) | A3 | a node per widget kind at 1.0 and 1.5; a slider drag undoes in one step | 2,000 | Sonnet |
| A5 | Live run state (launched through `crates/graft-ui/examples/dev_app.rs`, which builds a `LocalEngine` until M3 wires the binary; CPU-only diagnostic workers): node progress bars, cached badges, running pulse, error state with message and "show in log", preview thumbnails (`RenderImage` + `drop_image`), queue panel (graph, live node, step, ETA, per-node timeline, cancel), agent-edit highlight | `graft-ui` (run state, queue, `examples/`) | A4, K7, W3 | a 200-step diagnostic run with previews: screenshots mid-run, GPU atlas memory flat | 1,200 | Sonnet |
| A6 | Output viewer: viewer + gallery over manifests, compare (side by side, wipe, difference), manifest diff, reuse seed, PNG drop restores the graph, mask-painter editor, open `File<mime>` with the system app | `graft-ui` (viewer) | A5 | screenshots of each mode | 1,800 | Sonnet |
| A7 | Models, log, approvals: model picker popover on loader nodes and a Models dialog (badges, why-tooltip, hashing progress, search, drag to create a loader), log console (levels, worker tags), approval dialogs, start screen with templates. Graft is node-only | `graft-ui` (models, log, dialogs) | A6 | screenshots of the picker, the Models dialog and the Log tab; a loader created by dragging a model | 1,500 | Sonnet |
| A8 | Polish: breakpoint behaviour at ≈900 px, spacing/typography/state audit against tokens, error-state catalogue, `cargo xtask check-tokens` clean (A8 owns `xtask/src/tokens.rs` and may tighten it) | `graft-ui`, `xtask/src/tokens.rs` | A7 | screenshot matrix: every panel × two widths × two scales; `cargo xtask check-tokens` output | 800 | Sonnet |

Layout (owner decisions after the first plan, REQUIREMENTS §8): no sidebars. The window is a menu row, a row
of workflow folder tabs, a full-width canvas, one bottom dock (Queue, Outputs, Log) and a status bar. There is
no inspector, no model-browser panel and no generated-form view; their functions are inline on nodes, in popovers, in
dialogs and in menus. The packages above deliver pieces of it (A1 shell and dock, A3 canvas interaction,
A4 node content, A5 run state, A7 picker and dialogs, A8 menus, tabs and polish); owner refinements of the
canvas and menus (cascading menus, snap to grid, wire styles, minimap, node colours and context menu,
Reset to Defaults, display labels) were built in this lane under those packages and are audited in X10.

### Lane mcp (Rust)

| ID | Package | Owns | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|---|
| M1 | App IPC: endpoints (Unix socket, named pipe with a user-only DACL), token, messages, `IpcServer`, `IpcEngine`, engine lock, handover | `graft-ipc` | skeleton | with an in-crate stub engine example: attach from a second process, request/response and event stream; wrong token refused; handover transcript | 1,200 | Sonnet |
| M2 | MCP server: rmcp `ServerHandler`, every static tool, `set_selection`, recipe tools from interface schemas (constant-capable types only) + list-changed, progress notifications, client cancellation, thumbnails as image content, approval behaviour attached/headless | `graft-mcp` | M1 | scripted stdio sessions (initialize, tools/list, edit_graph, set_selection, run with progress, get_outputs with an image block, a recipe tool, a headless approval denied with its explanation) against the stub engine | 1,400 | Sonnet |
| M3 | CLI: every subcommand on `EngineApi` (attach if running, else headless), JSON lines, exit codes, Ctrl-C (cancel, then kill), `graph from-png`, `run --approve <kind>[=subject]` grants, Windows console attach; GUI start wires `LocalEngine` + `IpcServer` into the UI | `crates/graft` | M2, K7 | transcripts: run of a primitives graph and a diagnostic-worker graph, validation failure exit 2, PNG restore; a run needing `load_unsafe_model` denied without and approved with `--approve`; `graft mcp` against the real engine; GUI/headless handover with the GUI launched under the display lock | 900 | Sonnet |

### Integration (one validation, one landing)

| ID | Package | Owns | Needs | Evidence | Size | Model |
|---|---|---|---|---|---|---|
| X1a | Merge the lanes (core, workers, nodes, app, app-panels, app-media, mcp) into an integration branch (regenerate `Cargo.lock`), resolve seams, wire real manifests, CPU smoke run | root Cargo files, conflict files, generated manifests and schemas | all lanes | merge log, build, schema drift, manifest and graph checks, start-up without manifest warnings | 200 | Sonnet |
| X1b | Merge `lane/control`, regenerate its manifest | conflict files | X1a | merge log, build, manifest check | 100 | Sonnet |
| X2 | Sampler extension hook and regions: ControlNet and IP-Adapter apply through one hook (stacking, hires, tiled, face detail), `region` input on the samplers, SDXL preview matrix refit; the interim shim goes | `python/plugins` (core sampling, control, detect) | X1b | plain render hash unchanged by the hook; control and region gates re-run on the real hook | 700 | Opus |
| X3 | Runtime: VRAM control (Free VRAM and Unload Model nodes, loader `residency`, model state stream, free and unload API), media metadata through the SDK and protocol, approved models, pinned-memory release, manifest `category_labels` | worker, SDK, protocol, engine memory nodes | X1b | a FLUX → Free VRAM → SDXL run with VRAM before and after in the log; residency keeps and frees; no OOM retry on an emulated 12 GiB card | 1,400 | Opus |
| X4 | UI: media in the app (inline loader and preview nodes, compare, video, audio and text viewers, Locate, bundle open), Outputs selects the newest output, seed mode control | `graft-ui`, `graft-tokens` | X1b | in-app screenshots at 2000 and 900 px, scales 1.0 and 1.5 | 1,000 | Sonnet |
| X5 | Engine, CLI, MCP and the plugin developer backend: `graft plugin new`, `add`, `list`, `update`, `remove`, `reload` (CLI, engine, MCP), default plugin roots, workflow export and import, `export_workflow`, `close_document`, `set_active_document`, diagnostics with port labels | registry, core config and local engine, IPC, MCP, CLI | X1b | scaffold created and run, install from a local git repository, reload with edits visible through `describe_node`, graph export and import transcripts | 1,200 | Sonnet |
| X6 | Node manifests: nested categories and display labels, `residency` on every loader, port labels, workspace estimates for VAE decode, safe file prefixes | plugin manifests and nodes | X2, X3 | the category and label list per plugin, manifest checks, an emulated-12-GiB decode | 800 | Sonnet |
| X7 | UI: VRAM and RAM in the status bar, Run menu Free VRAM and Unload All Models, resident-models hover card, Reload Plugins, Window > Plugins, category labels in Add Node | `graft-ui` | X3, X4, X5 | screenshots of the status bar during a run and after Free VRAM, the Plugins window, a reload with the app running | 900 | Sonnet |
| X8a | Documentation for the owner decisions: REQUIREMENTS §8, this plan, removal of every remnant of the old generated-form view | `docs/` | X1a | the REQUIREMENTS and PLAN diffs; a text search for the old view with no hit outside the lane history notes | 300 | Sonnet |
| X8b | Plugin guide and porting checklist (also an agent skill), proven by a real port | `docs/plugins.md`, `docs/porting-a-model.md`, `examples/plugins/` | X3, X5 | each guide example built and run; a model ported through the checklist and driven over MCP | 1,200 | Opus |
| X9 | Product rename to Afterlab Graft across crates, packages, ids, file extensions, environment variables, CLI and strings | the whole repository | all above | a search for the old name with no hit; build; one workflow run; window title | one refactor | Sonnet |
| X10 | Final proof on real models: the full loop in the app, the CLI and MCP, FLUX → SDXL, offload and GGUF, cancel and worker kill, ControlNet and IP-Adapter graphs, media and compare, VRAM, plugins, bundles, the 1,200-node fixture; a screenshot audit of every UI requirement at 2000 and 900 px and scales 1.0 and 1.5; schema drift; privacy scan; this plan's §6 checked row by row. Gaps go to new fresh packages; when none remain the work lands once | integration-owned files and seam fixes | X9 | the evidence bundle, reviewed against §6 before landing | 800 + fixes | Opus |

Totals: 31 lane packages (10 on Opus: K1, K4, K6, W3, N1, N2, N3, N5, A2, A3; 21 on Sonnet), about
49,000 changed lines across Rust and Python, plus the integration packages X1a to X10.

Critical paths: core K1→K7 and workers W1→W4 run side by side (K6 needs W3 and W4); nodes N1–N2 need
nothing but the skeleton, N3 needs W2's `run_node`; app A1–A2 need nothing but the skeleton, A3 needs
K2; mcp M1–M2 use a stub engine, M3 needs K7.

## 5. Evidence a human must run

Agents never benchmark and never judge final visual parity alone. Before landing, the main session
asks the user to run and look at:

| # | What | How |
|---|---|---|
| H1 | Speed vs ComfyUI | Same graphs, seeds and settings in both tools on the same machine: SDXL v-pred 832×1216 28 steps + hires fix; FLUX dev fp8, GGUF Q8_0 and GGUF Q4_K_S 1024² 24 steps; FLUX schnell fp8 4 steps with sequential offload. Cold (first run) and warm (models resident) wall times per run and seconds per step. |
| H2 | Quality vs ComfyUI | Side-by-side renders of the same workflows (deterministic samplers should match closely; ancestral/SDE compositions should match, details may differ). This is where N1's gate meets ComfyUI: N1 itself uses self-consistency checks, so its acceptance never waits for H2. |
| H3 | Canvas at 1,000+ nodes | Pan, zoom and drag on the 1,200-node fixture and on a real large graph at scale 1.0 and 1.5: smooth, no hitches on zoom across LOD bands, widgets usable at full LOD. |
| H4 | UI polish at real sizes | Full app at ≈2000 px and ≈900 px window widths, scale 1.0 and 1.5: typography, spacing, states, docks, viewer compare. |
| H5 | Memory modes on small cards | FLUX under real 8–16 GB limits (or the emulated caps from N6 reviewed on the real card). |
| H6 | Windows | Named-pipe attach, worker spawn/kill (Job Object), long paths, environment update with a running worker (file locks), first-start antivirus scan delay shown as start-up progress (W3), shared-memory transfer through file mappings (a 4096² image between two workers, equal hashes, no mappings left behind), Credential Manager round trip through the credential facade (store, read, delete a dummy secret), console behaviour of `graft run` from cmd.exe and PowerShell. |

## 6. Requirements traceability

Every requirement of R§2 and R§4–R§10, with the package(s) that deliver it. R§3 items are contract
only (product scope); [contracts/README.md](contracts/README.md) shows where each fits.

| R§ | Requirement | Delivered by |
|---|---|---|
| 2 | Core loop: author → compile/type-check → schedule → supervised worker → live progress and previews → outputs with manifest → cached re-runs | K2, K4, K6, K7, W3, A3, A5, A6; proven in X1 |
| 2 | Same graph headless from the CLI and from an agent over MCP | M3, M2, M1; X1 |
| 2 | Node library for complex SDXL-family and FLUX.1 dev/schnell workflows incl. quantised FLUX and offloading | N1–N9 |
| 2 | Polished native UI on Graft's own design-token module | A1–A8 |
| 2 | Windows-aware architecture; no packaging | W3 (Job Object, short paths, env locks), W4 (file mappings), M1 (named pipes), M3 (console); H6 |
| 2 | Contracts accommodate R§3 without redesign | contracts (all); integration reviews |
| 3 | Further FLUX variants, newer image families | contract only — product scope (archs registered) |
| 3 | Large video models with audio, heavy model swapping | contract only — product scope |
| 3 | TTS (voice cloning, chunking, dialogue, subtitles) | contract only — product scope |
| 3 | Image and video upscaling (beyond the prototype's image upscaler), lip sync, future media types | contract only — product scope |
| 3 | Native workers (ONNX, ncnn) as alternative implementations | contract only — product scope (`WorkerKind::Native`, multiple `ImplSpec`) |
| 3 | WSL2 worker | contract only — product scope |
| 3 | ComfyUI-compatible worker; ComfyUI workflow import | contract only — product scope (`comfy` aliases declared) |
| 3 | Recipes as one file with model hashes, download sources, automatic download | contract only — product scope (`ModelRef.sources`, approvals) |
| 3 | Windows installer | contract only — product scope |
| 4 | Rust; UI on gpui-kit 0.13 only (GPUI via `gpui_kit::*`); Graft's own node canvas | skeleton; A1, A2 |
| 4 | No server, HTTP, web frontend or listening ports; one native binary; UI calls the core directly | skeleton; M1 (local socket / named pipe only), M3 |
| 4 | Core owns document, typed edit ops, undo/redo, validation, selection; UI and MCP edit only through ops | K2, K7; A3, M2 |
| 4 | Workers as supervised children: framed msgpack over stdio, no ports, on-demand spawn, idle shutdown, crash → restart with the job failing cleanly | W2, W3 |
| 4 | No PyO3; pure-Python SDK; protocol defined once in a schema | skeleton, W1 |
| 4 | uv-managed Python and environments; plugin lockfiles; compatible plugins share an environment; one worker per environment | W3 |
| 4 | Windows: GPU chains co-located, rare cross-worker moves via shared memory, short paths, file locking, antivirus, named pipes | K6 (placement), W4 (shm), W3 (paths, locks, antivirus-tolerant start-up progress), M1 (pipes); H6 (file mappings, scan delay) |
| 4 | Credentials in the OS keychain, never in graph files | K7 (credential facade, Secret Service round trip; documents never hold secrets); H6 (Credential Manager) |
| 4 | Worker kinds python (implemented), native, wsl2, comfy-compat (declared) | skeleton (protocol), W3 (launch refuses declared kinds) |
| 4 | Primitive/control nodes in Rust in-process; compiler folds constants | K5, K4 |
| 4 | Model files by content hash + friendly name + optional source; registry indexes folders, hash cache by path+size+mtime, header detection, configurable incl. ComfyUI layouts read-only | K3 |
| 4 | Static plugin manifests; listing and type checking without Python; core pack is an ordinary plugin | W1, K3, N3–N8 |
| 4 | Plugin developer experience: guide with worked examples, `graft plugin new`, Reload Plugins (app, CLI, MCP), install from a git URL or path with a Plugins list, porting checklist and agent skill | X8b (guide, checklist); X5 (CLI, engine, MCP); X7 (app); X10 |
| 4 | No plugin UI code; app widget kinds; new media types via type + container + viewer; `File<mime>` preview or system app | A4, A6, contracts (plugin-manifest §4) |
| 5 | Portable workflows between Linux and Windows; Export Workflow bundle, File > Open of a bundle, Locate; graph export and import on the CLI and MCP | K7, X5 (CLI, IPC, MCP), X4 (Open, Locate); H6 (Windows run) |
| 5 | Several workflows open as engine documents with independent undo; node colour, lock and title in the document | K7, A8; X5 (MCP document tools) |
| 5 | One file format; versioned node types with migrations; named ports; constant or link; separate layout | K1, K2 |
| 5 | Subgraphs as typed functions; map, loop, if, retry | K2, K4, K5, K6; N9 (retry example) |
| 5 | Parametric types; wrong-architecture links rejected while editing; lists vs batches; implicit map | K1, K2, K4, A3 |
| 5 | Compile: type check, pruning, folding, Merkle keys; content-addressed memory + disk cache; seeds resolved and recorded | K4, K6 |
| 5 | Manifest per output; PNG embeds it; dropping a PNG restores the workflow | K6, N7, A6, M3 |
| 5 | Side-effect nodes never cached, only on approved final outputs (accepted Retry attempts only), idempotency key | K4, K6, K7 |
| 5 | CPU noise with an explicit generator | W2 (`ctx.noise`, item replay), N1, N3 (CPU vs CUDA noise hash, cache-off re-run) |
| 6 | Resource-aware scheduler: declared models and VRAM, worker residency reports, swap-minimising order, co-located GPU chains | K6, W4 |
| 6 | Model manager: LRU, pinning, GPU → CPU → mmap tiers, `models.use()`; kill as fallback unload | W4, W3 |
| 6 | VRAM control: Free VRAM and Unload Model nodes, loader `residency`, model state stream, free and unload actions, status bar and hover card | X3 (runtime), X6 (loaders), X7 (app) |
| 6 | Per-step progress, live latent previews, reliable cancel, job queue | W2, N3, K6, A5 |
| 7 | Real-world SDXL community checkpoints incl. v-pred + zero-terminal-SNR, decoder-only VAEs, LoCon | N1, N4, N5 |
| 7 | Loaders: checkpoint (eps vs v-pred/ztsnr), VAE incl. decoder-only, LoRA (kohya, LoCon, LoHa; model/clip strengths; stackable), upscale model (spandrel), clip skip | N4 (clip skip −1/−2 pair), N5 (LoHa synthesised if none is local), N7 |
| 7 | Conditioning: SDXL encode with both encoders and size/crop, weighting `(word:1.2)` `[word]` `BREAK`, combine/concat, negatives | N4 |
| 7 | Latent: empty (presets), upscale, VAE encode/decode (tiled), noise mask, batch | N4 |
| 7 | Sampling: sampler + advanced; 8 samplers; 6 schedulers; eps, v, ztsnr; CFG rescale | N3 |
| 7 | Image: load, save (manifest), preview, scale (Lanczos), upscale with model, crop, composite/blend, LUT (.cube), colour adjust | N7 |
| 7 | Masks and detailing: detect (bbox/segm), SAM, grow/feather, crop → inpaint → stitch, face detailer | N8 |
| 7 | Tiled upscale with seam handling | N7 |
| 7 | Rust primitives: int, float, string, bool, seed modes, template/concat, wildcard banks, switch, math, compare, list make/index/length, map, if, retry | K5 (+ K6 regions) |
| 7 | FLUX transformer single file: bf16, fp8 e4m3fn/e5m2, GGUF (Q8_0, Q4_K_S, …), NF4 option | N2 (bf16 and e5m2 through local conversions), N6 (NF4 with VRAM) |
| 7 | FLUX text encoders CLIP-L + T5-XXL (fp16, fp8, GGUF with the llama.cpp key map); 16-channel AE | N2, N6, N4 |
| 7 | FLUX text encode with distilled guidance; schnell ~4 steps without guidance | N6 |
| 7 | Flow-matching sampling with resolution-dependent shift; euler family; simple/beta/normal | N3 (flow grids), N6 |
| 7 | FLUX img2img and masked inpaint | N6 |
| 7 | FLUX LoRA formats (kohya, XLabs, diffusers/ai-toolkit) | N5 (one sample per format, synthesised if none is local) |
| 7 | Memory modes for 8–16 GB cards (model offload, sequential offload, encoders on CPU) | N6, W4; H5 |
| 7 | ControlNet and IP-Adapter through one sampler hook, regions, stacking, hires and tiled passes | X2, X6; X10 |
| 7 | Media nodes: load, preview and compare for image, video, audio and text; inline previews on nodes; compare modes; media viewers in Outputs | X3 (media metadata), X4 (app), X6 (media plugin); X10 |
| 7 | Mixed-family graphs; scheduler handles the swaps | K6; X1 (FLUX → SDXL example) |
| 7 | PyTorch + diffusers/transformers components (no monolithic pipelines), k-diffusion-style samplers, spandrel, safetensors | N1–N8 |
| 7 | Quality and speed comparable to ComfyUI (SDPA, models resident between runs) | N1, N2 gates, W4 (residency); H1, H2 |
| 8 | Single design-token module (colours, ladder, radii, spacing, sizes, elevation, type, states, motion, socket palette); dark; Inter + Geist Mono | skeleton, A1; A8 (`cargo xtask check-tokens` clean) |
| 8 | Canvas pan/zoom with real gpui-kit widgets (rem zoom), level-of-detail drawing | A2 |
| 8 | Bézier wires coloured by socket type; hover/selection states | A2, A3 |
| 8 | Marquee, multi-select drag, type-compatible snapping, Esc cancels, one gesture state machine | A3 |
| 8 | Undo/redo, copy/paste, delete, add-node palette, reroutes, frames/groups | A3 |
| 8 | Viewport culling for 1000+ nodes | A2; H3 |
| 8 | Live preview thumbnails, per-node progress and error states | A5 |
| 8 | No sidebars: menu row, workflow tab row, full-width canvas, one bottom dock (Queue, Outputs with viewer, gallery and compare, Log; collapsible, resizable, remembered), status bar; no inspector or model-browser panel | A1, A5, A6, A8; X10 audit |
| 8 | Inspector functions inline: inputs on the node, errors with fix and "show in log", run info in the node hover card and Queue, interface and recipe dialog in the Graph menu | A4, A5, A7; X10 audit |
| 8 | Node-only (no generated-form view): `interface`, Publish Recipe and recipes stay for MCP recipe tools and `graft run` overrides | A7 (removal), A4 (dialog), M2; X8a (docs), X10 |
| 8 | Model picker popover on loader nodes; Models dialog (Window) with drag to create a loader; Locate on nodes with missing files or models | A7; X4 (Locate); X10 |
| 8 | Menu row: brand icon, product name, File / Edit / View / Window / Help, one run button at the far right (run options in its state, tooltip and dropdown) | A8; X9 (the word); X10 |
| 8 | Workflow folder tabs: one engine document per tab, unsaved dot, close, "+", middle-click, reorder, overflow, Ctrl+Tab / W / T; subgraph breadcrumb | A8, A5; K7 (documents); X10 |
| 8 | Status bar: engine state, running node and step (click pans), GPU VRAM and RAM, queue count | A5, A8; X7 (VRAM and RAM) |
| 8 | Cascading menus with an icon column, shortcuts shown, aligned dropdowns; Add Node category tree and palette tree | A4, A8; X6 (nested content); X10 |
| 8 | Dotted grid, snap to grid, node drop shadows, brand icon, header category label, no layout shift at compact zoom | A4, A8; X10 |
| 8 | Wire styles (spline, angled, straight) correct at every zoom, hit-test, insert-on-link and pickup; continuous wires at far zoom | A3, A8; X10 |
| 8 | Node activity indicator, progress steps, edge indicator, status bar and Queue name the running node | A5; X10 |
| 8 | Minimap and zoom controls | A3; X10 |
| 8 | Node colours, node context menu (Rename, Lock, Mute, Bypass, Dissolve, Colour, Collapse, ...), Reset to Defaults | A3, A4; K7 (document fields); X10 |
| 8 | Category display labels, nested category paths, port display labels | X3 (manifest field), X6 (paths, labels), X7 (UI); A8 (title-casing); X5 (diagnostics) |
| 8 | Seed mode control; Outputs selects the newest output | X4 |
| 8 | Polished at ≈2000 and ≈900 px, scale 1.0 and 1.5 | A8; H4 |
| 9 | `graft mcp` (stdio, rmcp) attaches to the running app via local socket / named pipe, else headless | M1, M2 |
| 9 | Tools: search_nodes, describe_node, get_graph, edit_graph, validate_graph, run, job_status (progress), get_outputs (thumbnails, paths), list_models | M2 |
| 9 | Each published recipe as its own typed tool | M2, K7 |
| 9 | Risky actions require approval in the app | K7 (policy: remembered, CLI grants, headless denial), M2, M3 (`--approve`), A7 |
| 9 | `graft run <graph.json>` headless with the same core | M3 |
| 10 | Conventional Commits; small coherent commits | every package |
| 10 | Files under 700 lines; DRY, modular, secure by default | every package (token-protected user-only IPC, no pickle across boundaries, offline model hubs, approvals) |
| 10 | Local dev configuration in `.graft-dev/` or environment variables, never tracked | K7 (config layering), skeleton `.gitignore` |

## 7. Risks and fallbacks

| Risk | Retired by | Fallback (one module changes) |
|---|---|---|
| gpui-kit widgets distort under rem zoom (px paddings, borders, icons) | A2 | Graft-owned rem-only controls for slider, number, toggle, select trigger, seed; gpui-kit `Input` kept for text |
| Canvas cost at 1,000+ nodes (elements, wire tessellation, text) | A2, H3 | lower LOD thresholds; cached wire paths while the viewport is still; straight wires below compact LOD |
| Gesture conflicts (slider moves the node) | A3 | widget slots always own the pointer from mouse-down; node drag only from header and body background |
| v-pred + ztsnr numerics, text-encoder rules, prompt weighting | N1, H2 | per-rule switches in the encoder; the denoiser is one function |
| LoRA key coverage | N1, N5 | unmatched keys fail loudly with a report |
| FLUX loading without gated repos; fp8 tensors stored entirely in fp8; GGUF T5 must stay quantised | N2 | NF4 or bf16 path; encoders on CPU |
| Group offloading combined with GGUF parameters (unverified) | N6 | model offload for GGUF in low-VRAM mode |
| Worker hangs / crashes wedging the queue; stray prints corrupting frames | W3 | cancel escalates to kill; protocol over a dedicated pipe |
| Stale cache hits | K4, K6 | dev flag that recomputes on a hit and compares |
| Parallel lanes sharing one GPU, one off-screen output and one engine endpoint | §3 workflow | `GRAFT_GPU_LOCK` / `GRAFT_DISPLAY_LOCK` flocks, `CUDA_VISIBLE_DEVICES=` outside the nodes lane, per-lane `GRAFT_DATA_DIR` |
| Headless engine + GUI on one machine | M1 | GUI refuses to start while a headless engine runs and explains how to stop it |
| diffusers private helpers change | N2, N5 | diffusers pinned to 0.43.*; touch points isolated in two modules |
| Windows behaviour is not exercised inside the lanes | H6 | every Windows path isolated in `platform` modules with stated behaviour |

## 8. Open questions

1. **Licences.** Graft's own licence is not chosen yet; the plugin manifests leave `license` empty.
   The detection plugin depends on AGPL-3.0 ultralytics and is isolated in its own plugin; whether it
   ships bundled, as an optional download, or is replaced by a non-AGPL detector is the maintainers'
   call. Every node that needs detection (Detect, SamSegment, SplitDetections, FaceDetailer) lives in that
   plugin, which declares `requires: {"graft.core": "^0.1"}`; leaving it out removes them together and
   leaves no core node broken.
2. **Reference renders for parity.** H2 compares against ComfyUI renders with known seeds and settings:
   reference renders from any ComfyUI install, generated with the user's permission, or existing ComfyUI
   PNGs whose embedded workflows use only core nodes, plus visual comparison for the rest.
3. **FLUX dev default shift.** Default here: resolution-dependent (μ from 0.5 at 256 tokens to 1.15 at
   4096); a fixed shift is selectable with `SetFlowShift`.
4. **CUDA wheel set.** Default: lock for CUDA 13.0, with 12.8 and CPU as alternative indexes chosen from
   the driver at environment creation.
5. **Windows console.** One GUI-subsystem `graft.exe` that attaches to the parent console, or an extra
   console-subsystem `graft-cli.exe` from the installer.
6. **Toolchain.** gpui-kit 0.13 requires Rust ≥ 1.100; the repo pins 1.100.1.

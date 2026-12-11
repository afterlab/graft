<!-- proposal-risk, part 3 of 3; continued from part-2.md -->

## 9. MCP and CLI

### 9.1 `leaxer mcp` (rmcp, stdio)

On start it tries the app endpoint (§4.9). **Attached:** every tool call becomes a `CoreRequest` to the running app,
so edits appear live in the editor (origin `Mcp { client }`, shown in the undo history) and approvals pop up in the
app. **Headless:** no app running → it opens its own `Session` (same core); approval-gated actions are refused with
"requires approval in the Leaxer app".

| Tool | Input | Output |
|---|---|---|
| `search_nodes` | `{ query, input_type?, output_type?, limit? }` | node summaries (type id, display, ports with types) |
| `describe_node` | `{ type }` | full manifest entry incl. widgets, defaults, constraints, docs |
| `get_graph` | `{ graph? , include_layout? }` | document JSON (layout omitted by default) + diagnostics |
| `edit_graph` | `{ graph?, ops: EditOp[] }` (JSON schema generated from the Rust enum) | `Applied` revision + diagnostics; one transaction = one undo step |
| `validate_graph` | `{ graph? }` | diagnostics |
| `run` | `{ graph?, inputs?: { interface_id: value }, wait?: bool }` | `job_id`; with `wait` and a progress token, progress notifications until done |
| `job_status` | `{ job_id, wait_ms? }` | state, per-node progress; emits `notifications/progress` while waiting when a token was given |
| `get_outputs` | `{ job_id, thumbnails?: bool }` | `ContentBlock::image` thumbnails (≤ 512 px, PNG/JPEG base64) + absolute paths and manifest summaries for full-size media |
| `list_models` | `{ kind?, arch?, query? }` | registry records (name, hash, arch, variant) |
| `recipe_<name>` (one per published recipe) | JSON schema derived from the recipe's `interface.inputs` (Int → integer with min/max, Float → number, String → string, Bool, Seed → integer or "random", Enum → enum, image → path within allowed roots, model → enum of matching registry names) | same as `run` + `get_outputs` |

- Dynamic tools: `list_tools` is implemented by hand (static tools + current recipes); recipe changes trigger
  `notify_tool_list_changed`.
- **Approval-gated:** model downloads, environment installs/updates, running graphs that contain side-effect nodes,
  reading files outside allowed roots. The approval dialog shows the exact action and the requesting client.
- Agent edits go through the same validation as the UI; an invalid op returns a tool error with the diagnostic,
  never a partial edit.

### 9.2 CLI

```text
leaxer                                 start the app (GUI)
leaxer run <graph.leaxer.json | output.png> [--set node.port=value]... [--input id=value]...
           [--out <dir>] [--seed-from-manifest] [--json]      run headless with the same core; progress lines or JSON events
leaxer mcp                             MCP server on stdio (attach or headless)
leaxer models [scan|list] [--kind ..] [--arch ..]           registry utilities
leaxer env [list|create|repair]        Python environment management
```

`leaxer run` exit codes: 0 success, 2 validation error, 3 job failed, 4 cancelled (Ctrl+C sends cancel, a second
Ctrl+C kills the worker). Local configuration comes from `LEAXER_MODEL_DIRS`, `LEAXER_DATA_DIR` and, in a
checkout, `.leaxer-dev/config.toml`.

## 10. Windows considerations

| Concern | Design |
|---|---|
| No CUDA IPC | Never used on any OS. GPU chains stay in one worker by placement; cross-worker transfers go GPU → CPU → memory-mapped temp file → CPU → GPU via explicit `Transfer` tasks |
| Named pipes vs Unix sockets | App endpoint via `interprocess` local sockets: named pipe `\\.\pipe\leaxer-<user-hash>` with a current-user-only DACL; Unix socket in the runtime dir (0600) elsewhere. Workers use anonymous pipes (stdio) on all OSes |
| MAX_PATH | Data root `%LOCALAPPDATA%\Leaxer`; environments at `e\<8 chars>`, uv cache `uvc`, managed Python `py`; Rust uses verbatim (`\\?\`) paths for file operations; model paths are only passed, never constructed deep |
| File locking | Workers mmap model files: deleting/moving a model offers "unload and retry"; environment updates stop the environment's workers first and swap directories atomically; cache files written to temp + rename |
| Antivirus | First torch import can take minutes under real-time scanning: ready timeout is long on first start, the worker can be pre-warmed at app start (setting), and the queue shows "starting Python environment" instead of looking hung |
| Process lifetime | Workers in a Job Object with kill-on-close; spawned with `CREATE_NO_WINDOW`; stdin EOF also ends them |
| GUI vs console | One binary built for the GUI subsystem. Subcommands call `AttachConsole(ATTACH_PARENT_PROCESS)` for interactive terminals; MCP clients spawn with redirected std handles, which GUI-subsystem processes inherit, so stdio MCP works. Not verified on Windows in this build (R12) |
| Credentials | `SecretRef { service, account }` values resolved through the OS keychain (Credential Manager / Secret Service / Keychain) via the `keyring` crate; never stored in graphs or manifests. No node uses secrets in this build |
| GPU stack | Torch extra chosen by driver version; bitsandbytes (NF4) optional and reported unavailable rather than failing the environment |
| Line endings / paths in documents | Documents store forward-slash relative paths for files under allowed roots; model references are hashes plus names |

## 11. Secure-by-default rules

- No listening TCP ports anywhere; the app endpoint is user-only and token-authenticated.
- Workers run with a scrubbed environment and offline flags for Hugging Face libraries; no runtime downloads.
- Pickle-based files load only through restricted unpicklers: spandrel's `RestrictedUnpickle` (upscalers),
  `torch.load(weights_only=True)` (SAM; the loader passes it explicitly instead of relying on torch's default),
  ultralytics with `ULTRALYTICS_SAFE_LOAD=1`. A file that needs unrestricted unpickling is refused with an explanation.
  Diffusion checkpoints are safetensors or GGUF only.
- File inputs (LoadImage, LUTs, wildcard banks) are confined to configured roots; saves are confined to the output
  directory; filename templates are sanitised.
- Side-effect nodes (none ship in this build) require approval and carry idempotency keys.

## 12. Build plan

### 12.1 How the work is organised

- Four lanes run in parallel, one agent at a time per lane, each package handled by a fresh agent that hands off
  through commits and the lane plan file (`docs/design/plan-<lane>.md`, written by the lane's scoping agent from this
  proposal). Packages are sized S (≲ 500 changed lines), M (≲ 1 500), L (≲ 3 000), Python included.
- **Risk-first order:** each lane's first substantial package is its gate (marked ◆). Gates produce the evidence
  named in §1; dependent packages start only after the gate's evidence is reviewed.
- **Evidence, not test suites:** every package ends by running the real thing and saving its artefacts (images,
  screenshots, CLI/MCP transcripts) under `.leaxer-dev/evidence/<package>/` (gitignored) with a short note in the
  lane plan file listing what was looked at.
- **GPU serialisation:** only one package uses the GPU at a time; GPU runs are wrapped in
  `flock .leaxer-dev/gpu.lock <command>` so lanes C and D never overlap on the device.
- **UI evidence:** captured from the real app window on an off-screen compositor output configured at the target
  width (~2000 and ~900 logical px) and scale (1.0 and 1.5); files stay in `.leaxer-dev/`.
- **Model choice:** Sonnet for packages this document fully specifies; Opus where correctness depends on subtle
  numerics or novel GPUI work (gates, type system/compiler, sampling, LoRA mapping, model pool).
- **One validation, one landing:** all lanes land together after package V1 passes.

### 12.2 Lane A — core engine (Rust)

| ID | Package | Deliverable and evidence | Needs | Size | Model |
|---|---|---|---|---|---|
| A1 | Workspace and protocol | workspace with all crates stubbed; `leaxer-protocol` types; `gen-schema` → committed schema; `tools/gen_protocol.py` → committed msgspec structs; `.leaxer-dev/config.toml` / env loader | — | M | Sonnet |
| A2 ◆ | Worker supervision gate (R10, R11) | uv env creation for one plugin lock; supervisor state machine; framing; minimal `leaxer_sdk.worker` (handshake, fd claim, Execute, Cancel, heartbeat) with diagnostic nodes (sleep, stdout spam from Python and C, allocate VRAM, crash); `leaxer run` on a two-node JSON. Evidence: transcripts of kill -9 mid-task, cancel within one step, hang → kill, idle shutdown with before/after VRAM, stdout spam with intact frames | A1 | L | Opus |
| A3 | Graph and types | `leaxer-graph` complete (types, unification, auto-map typing, document, ops + inverses, undo/redo + coalescing, selection, validation, migrations, JSON) and the edit/undo/selection part of `Session`. Evidence: example graphs in `docs/examples/` load, edit via a debug CLI, undo/redo round-trip printed | A1 | L | Opus |
| A4 | Model registry (R7, R8) | roots, safetensors + GGUF header parsing, detection table with rule names, SHA-256 cache in redb, watching; `leaxer models list`. Evidence: listing over the configured folders with every file classified, second run shows cached hashes | A1 | M | Sonnet |
| A5 | Catalog and primitives | manifest loading, version resolution, widget hints; `leaxer.prim` nodes incl. wildcard engine and the documented PRNG; If/Switch/Map/Loop/Retry runtime pieces. Evidence: a primitives-only graph runs via `leaxer run` without starting Python (process list shown) | A3 | M | Sonnet |
| A6 | Compiler, cache, scheduler (R13) | resolve/check/prune/fold, seeds, Merkle keys with impl hash, plan + dynamic regions, scheduler with model affinity, residency tracking, memory/disk cache with bit-exact export, manifests + PNG iTXt. Evidence: run → re-run full hit with identical output hash; edit a node's Python code → miss; swap model file → miss; mapped two-model graph shows one swap in the log | A2, A3, A4, A5 | L | Opus |
| A7 | Session, endpoint, CLI | queue/jobs/events/approvals in `Session`; local socket / named pipe endpoint with token; full `leaxer run` (overrides, PNG restore, exit codes). Evidence: CLI transcripts; second process attaches and receives events | A6 | M | Sonnet |
| A8 | MCP server | all tools of §9.1, recipe tools with schemas, progress notifications, list-changed, attach and headless modes, approval refusal headless. Evidence: MCP session transcripts (tools/list, edit_graph, run with progress, get_outputs with an inline thumbnail) in both modes | A7 | M | Sonnet |

### 12.3 Lane B — UI (Rust, gpui-kit)

| ID | Package | Deliverable and evidence | Needs | Size | Model |
|---|---|---|---|---|---|
| B1 | Tokens and shell | `leaxer-tokens` (all token families incl. socket palette), theme bridge, fonts, window + dock with stub panels, `tools/lint-tokens.sh`. Evidence: shell screenshots at 2000/900 × 1.0/1.5 | A1 | M | Sonnet |
| B2 ◆ | Canvas gate (R1, R2) | `WithRemSize`, geometry, grid index, wire batching, LOD bands, culling, real gpui-kit widgets in nodes, frame-time overlay, synthetic 1200-node graph from a fixture catalog. Evidence: screenshots per zoom (0.3, 0.6, 1.0, 1.6, 2.0) and scale; typing/focus/slider at each zoom; overlay readings while panning | B1 | L | Opus |
| B3 ◆ | Gestures and editing (R3) | gesture state machine, selection/marquee/multi-drag, wire drag with type-filtered snapping, Esc, reroutes, frames, copy/paste/duplicate/delete, undo/redo through `Session`, add-node palette (fuzzy, wire-context filtering). Evidence: end-state screenshots for each checklist gesture in §8.4 | B2, A3 | L | Opus |
| B4 | Widgets and inspector | all widget kinds of §8.5 (mask painter's editor lives in B6), inspector panel, merge-key coalescing. Evidence: screenshot of a node per widget kind at 1.0 and 1.5; undo of a slider drag is one step | B3 | L | Sonnet |
| B5 | Live run state (R14) | per-node progress/cached/error states, preview thumbnails with `drop_image` lifecycle, queue panel with residency. Evidence: 200-step run with previews: responsiveness note, atlas memory flat, screenshots mid-run | B3, A7 | M | Sonnet |
| B6 | Output viewer | viewer, gallery over manifests, compare (side-by-side, swipe, difference), restore from PNG drop, mask painter mode. Evidence: screenshots of each mode | B5 | L | Sonnet |
| B7 | Model browser, log, app mode | model browser with badges and detection reasons, drag-to-create loaders, log console, app mode form from `interface`. Evidence: screenshots; a run started from app mode | B5, A4 | M | Sonnet |
| B8 | Polish | layout rules at ~900 px, spacing/typography/state audit against tokens, lint clean. Evidence: full screenshot matrix (panels × widths × scales) | B4, B6, B7 | M | Sonnet |

### 12.4 Lane C — Python SDK, SDXL family, image, detection

| ID | Package | Deliverable and evidence | Needs | Size | Model |
|---|---|---|---|---|---|
| C1 ◆ | SDXL parity gate (R4, R5, R7; R6 smoke) | standalone dev script (no SDK) with bundled configs/tokenizers: single-file UNet/CLIP-L/CLIP-G/VAE, eps and v/ztsnr denoisers, euler, dpmpp_2m + karras, dpmpp_2m_sde, CPU noise, ComfyUI-rule text encoding with weights, decoder-only VAE decode, LoCon applied via the traced key map. Evidence: image grid vs ComfyUI reference renders with PSNR for deterministic samplers; LoRA mapping report with zero unmatched keys | — | L | Opus |
| C2 | SDK and model pool | node API, decorators, `leaxer-sdk manifest`, value store, `Ctx`, model pool (tiers, pin, LRU, residency frames), memory-mode framework, OOM retry, dev mutation check; builds on A2's worker core. Evidence: worker log showing tier moves under a VRAM cap | A2, C1 | L | Opus |
| C3 | Sampling library and previews | all samplers, schedulers, denoisers, CFG rescale, advanced sampler, noise mask, CPU noise/Brownian tree; `tools/fit_preview_factors.py` and fitted SDXL matrix. Evidence: sampler × scheduler grid on eps and v/ztsnr; preview frames saved alongside finals | C2 | L | Opus |
| C4 | SDXL nodes | loaders (§7.1 SDXL rows), conditioning nodes, latent and VAE nodes incl. tiled and decoder-only rules, manifest regenerated. Evidence: hires-fix graph (base → latent upscale → second pass) via `leaxer run`; BREAK and weighting comparisons | C3, A6 | M | Sonnet |
| C5 | LoRA engine (R6) | parsers (kohya, LoCon incl. Tucker, LoHa, LoKr, diff, DoRA), traced SDXL map, TE maps, FLUX tables with slices, merge and on-the-fly application in the pool, model/clip strengths, stacking. Evidence: strength sweeps (0/0.5/1) for a kohya LoRA and a LoCon LoRA; two-LoRA stack; mapping reports | C4 | L | Opus |
| C6 | Image, upscale, tiled upscale | §7.5 nodes, LUT loader, spandrel upscaler with restricted unpickling, TiledUpscale with all seam modes. Evidence: 2× tiled upscale with seam fix on/off crops; LUT before/after | C4 | L | Sonnet |
| C7 | Detection and detailer (R15, R16) | `leaxer-detect` package: detector + SAM loaders with safe loading, Detect, SamSegment, SegsToMask, mask ops, CropToMask/StitchCrop (core), FaceDetailer subgraph. Evidence: before/after face detail on a multi-face image; masks visualised | C6 | L | Sonnet |

### 12.5 Lane D — FLUX.1

| ID | Package | Deliverable and evidence | Needs | Size | Model |
|---|---|---|---|---|---|
| D1 ◆ | FLUX gate (R9) | standalone dev script with bundled dev/schnell/AE/CLIP-L/T5 configs and tokenizers: transformer from fp8 and GGUF (Q8_0, Q4_K_S), T5 from fp16/fp8/GGUF (GGUF kept quantised), AE decode, flow Euler with auto and fixed shift, dev with guidance, schnell in 4 steps. Evidence: image grid per weight variant with resident VRAM and step time printed | — | L | Opus |
| D2 | Memory modes and NF4 | model offload, group/sequential offload, encoders on CPU, NF4 via bitsandbytes; integrated into the C2 pool when available. Evidence: the same prompt under emulated 8/12/16 GB caps with peak VRAM per mode | D1, C2 | M | Sonnet |
| D3 | FLUX nodes | §7.1–7.4 FLUX rows: LoadDiffusionModel, LoadFluxTextEncoders, TextEncodeFlux, FluxGuidance, ModelSamplingFlux, EmptyLatent flux1, flow wrapper (pack/unpack, ids), img2img and masked inpaint, simple/beta/normal schedulers checked. Evidence: dev, schnell, img2img and inpaint outputs via `leaxer run` | C3, D2 | M | Sonnet |
| D4 | FLUX LoRA formats | kohya, XLabs, diffusers/ai-toolkit tables and fused-qkv slicing on the C5 engine, fp8/GGUF on-the-fly application. Evidence: strength sweep per format with mapping reports | C5, D3 | M | Sonnet |
| D5 | Mixed-family run | FLUX base → SDXL detail graph mapped over a 4-seed list; scheduler log shows a single family swap. Evidence: outputs + residency log | D3, A6, C4 | S | Sonnet |

### 12.6 Validation and landing

| ID | Package | Deliverable and evidence | Needs | Size | Model |
|---|---|---|---|---|---|
| V1 | End-to-end validation | real complex workflow built in the editor: v-pred/ztsnr checkpoint, clip layer −2, weighted wildcard prompt, two LoRAs (one LoCon), hires fix, FaceDetailer, TiledUpscale, LUT, save — run from the UI, from `leaxer run` on the saved PNG, and from MCP attached to the app; second run is a full cache hit; worker kill mid-run recovers; FLUX graph from MCP; screenshot matrix; licence notes for vendored code; privacy scan of tracked files. Evidence bundle reviewed before the single landing | all | M | Sonnet |

Rough total: about 35–45 k changed lines across Rust and Python, 10 Opus packages and 19 Sonnet packages.

## 13. Open decisions

1. **Licence of the detection package.** ultralytics is AGPL-3.0. This proposal isolates detection in
   `leaxer-detect` (still built and shipped with the prototype, sharing the environment) so the core pack stays
   clean; the project licence and whether `leaxer-detect` carries AGPL-3.0 are a maintainer decision.
2. **Reference renders for the parity gates.** C1 needs ComfyUI renders with known seeds/settings. Default:
   reuse existing ComfyUI PNGs whose embedded workflow contains only core nodes, plus visual comparison for the
   rest. Reference renders from any ComfyUI install are generated only with the user's permission.
3. **FLUX dev default shift.** Requirements ask for resolution-dependent shift; ComfyUI's default without a
   ModelSamplingFlux node is fixed μ = 1.15. Default here: auto (resolution-dependent), fixed selectable.
4. **CUDA wheel set.** Default: lock extras for CUDA 13.0 and 12.8 plus CPU, chosen by driver at environment
   creation.
5. **Windows verification.** Everything in §10 is designed here and verified by the human-run Windows
   checks (H6) on Windows with an NVIDIA GPU.

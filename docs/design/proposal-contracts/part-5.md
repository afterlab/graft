<!-- proposal-contracts, part 5 of 5; continued from part-4.md -->

## 16. Product-scope accommodation (R§3) — no contract changes needed

| scope item | how the contracts already carry it |
|---|---|
| FLUX Fill / Kontext / Redux / depth / canny | archs `flux1.fill/kontext/depth/canny` registered under `flux1`; new loader/encode nodes declare `Model<A: flux1.fill>` etc.; conditioning `extras` carries reference latents / image embeddings; Redux = a node producing `Conditioning<flux1>` from `Image` |
| Newer image families | a plugin registers a new arch + nodes; Sampler is generic over `A`; model sampling kinds are descriptor data |
| Large video models with audio, heavy swapping | `Video`/`Audio` types and `ValueMeta` exist; `ModelCmd::Prefetch/TrimVram/Offload` + mmap tier + kill-to-unload; `resources.vram_hint_mb` and lease-based GPU scheduling; `file`/`chunked` transfer for very large values |
| TTS (voice cloning, chunking, dialogue, subtitles) | `Audio`, `List<String>` chunking via implicit map, `Opaque<tts.voice>` for embeddings, `File<text/vtt>` for subtitles, `Loop` for dialogue turns |
| Image and video upscaling | `UpscaleWithModel` pattern; video = map over frames or a video-native node; native ncnn implementation as an alternative `ImplSpec` |
| Lip sync | node `(Video, Audio) → Video`; nothing new in the type system |
| Any future media type | `Opaque` + `File<mime>`; viewer registry by mime with system-default fallback |
| Native workers (ONNX, ncnn) | `WorkerKind::Native`, `WorkerLaunch::Native`, multiple `ImplSpec`s per node with priority/platforms |
| WSL2 worker | `WorkerLaunch::Wsl2`, `path_map`, transfer capability negotiation (no shm → chunked/file) |
| ComfyUI-compatible worker | `WorkerKind::ComfyCompat`, `Opaque<comfy.*>` types for its native values, manifests produced by a scan at install time |
| Recipes (one file, auto download) | graph `interface` + `meta.recipe` + `ModelRef.sources` + `requires.plugins`; a recipe file = graph JSON with those sections filled; downloads go through `ApprovalKind::Download` and are verified by SHA-256 |
| ComfyUI workflow import | `NodeSpec.comfy` aliases (class type, input renames, `widgets_values` order) let an importer map workflows mechanically |
| Windows installer | single binary + bundled uv; data layout already short-path |

## 17. Verified and unverified claims

Verified against source during this design (crate registry sources or the upstream repositories at
the pinned versions):

- gpui-kit 0.13.0 depends on GPUI as `gpui-pre = 0.3.16` and re-exports it as `gpui_kit::*`, plus
  `base`, `component`, `assets`, `application()`, `init()`, `open_window()` and an `actions!` macro that
  works without depending on GPUI directly.
- GPUI: `canvas(prepaint, paint)`; `PathBuilder::stroke/fill/cubic_bezier_to/dash_array`; `Window::paint_path`,
  `paint_quad`, `paint_image`; `RenderImage` holds BGRA frames from the `image` crate (0.25);
  `ImageSource::Render(Arc<RenderImage>)`; `Window::drop_image`; `set_rem_size`, `with_rem_size` (valid
  during layout/prepaint/paint), and `request_layout` converts rems with the current rem size;
  `AnyElement::layout_as_root/prepaint_at`; `insert_hitbox`, `on_mouse_event`, `scale_factor`;
  `text_system().add_fonts`.
- gpui-component 0.13.0: control heights and text sizes come from rem-based helpers (`h_8`, `text_sm`)
  while focus rings and some paddings are fixed pixels; `Root` sets the rem size from
  `theme.font_size` each frame; `Theme::global_mut`; dock `Panel` trait, `DockArea::set_center/dump/load`;
  modules `command`, `slider`, `select`, `input` (incl. number input, textarea), `color_picker`,
  `switch`, `table`, `form`, `menu/context_menu`, `notification`, `virtual_list` exist.
- rmcp 3.13.0: `ServerHandler::list_tools/call_tool` can be implemented by hand; `CallToolResponse`
  wraps `CallToolResult`; `RequestContext` has a cancellation token, meta (`get_progress_token`) and a
  peer; `notify_progress`, `notify_tool_list_changed`; `Content::image(data, mime)`; `transport-io`
  stdio; errors for the caller belong in `CallToolResult::error`.
- diffusers 0.43.0: `from_single_file` accepts a local `config` path and a `quantization_config`, and
  without `config` fetches the inferred Hub repo (FLUX → gated BFL repos); FLUX dev/schnell detection by
  `guidance_in` keys; the single-file converters named in §13.2; GGUF quantiser types incl. Q4_K/Q5_K/
  Q6_K/Q8_0 and `GGUFLinear`; `enable_layerwise_casting` / `apply_layerwise_casting`;
  `apply_group_offloading` (block-level, streams); `BitsAndBytesConfig` (nf4); kohya/XLabs FLUX LoRA
  converters; `FluxTransformer2DModel` multiplies `timestep` and `guidance` by 1000 internally;
  `FluxPipeline` `calculate_shift` (256→4096 tokens, 0.5→1.15).
- BFL reference code: schnell sampled without shift, T5 length 256 (schnell) / 512 (dev), AE scale
  0.3611 / shift 0.1159 / 16 channels, `guidance_embed` true for dev and false for schnell, noise from
  a CPU generator.
- transformers 5.x supports T5 GGUF files and dequantises them at load.
- spandrel 0.4.2 `ModelLoader.load_from_file` and descriptor fields (scale, size requirements, tiling);
  segment-anything `sam_model_registry`/`SamPredictor`; ultralytics 8.4 is AGPL-3.0.
- The `v_pred` / `ztsnr` marker-key convention for v-prediction (+ zero-terminal-SNR) SDXL checkpoints.

Not verified (from memory or to be confirmed by the first real run of the package that relies on it):

- `SharedMemory(track=False)` exists from Python 3.13; Rust's automatic verbatim long-path handling.
- Text measurement of gpui-kit inputs when laid out via `layout_as_root` inside `with_rem_size` behaves
  exactly as rem scaling predicts (expected, because text sizes are rems).
- Suitability of gpui-kit's `command` component as the add-node palette (fallback: `searchable_list` in a
  popover).
- Cost of re-tessellating ~1500 Bézier wires per frame with `paint_path` at 1000+ nodes (fallbacks:
  straight segments at low zoom, skip wires shorter than a pixel, cache per-revision polylines).
- `from_single_file + BitsAndBytesConfig` with an fp8 source; group offloading combined with GGUF
  parameters; fp8 tensors through `convert_flux_transformer_checkpoint_to_diffusers`; decoder-only VAE
  key conversion (the converter may expect encoder keys — a small decoder-only mapping is the fallback).
- SDXL VAE scale factor 0.13025 (well known; read it from the vendored config).
- Whether spandrel loads `.pth` with `weights_only=True` (decides how often the unsafe-model approval
  appears).
- `interprocess` support for a custom named-pipe DACL (fallback: create the pipe with `windows-sys`).
- Windows `AttachConsole` ergonomics for `leaxer run` in `cmd.exe`.


---

## 18. Build plan

Five lanes build in parallel; within a lane, packages run one at a time in the order listed, each by
a fresh agent that starts from this document and the lane's previous commits. A package starts when
everything in its "needs" column is committed. Every lane's first package needs nothing except
L1.1 (the contract crates, small, first in lane 1), so no lane waits on another lane's large work.
Done means: it builds, it runs, and the package's real output (image, CLI transcript, screenshot) was
produced and looked at — no test suites.

Size: **S** ≈ up to 600 lines, **M** ≈ 600–1500, **L** ≈ 1500–3000 (code, excluding vendored configs).
Model: Sonnet unless the package needs open-ended judgement on numerics, concurrency or a novel UI
element.

### Lane 1 — Core and agent surface (Rust)

| id | package | deliverable | needs | size | model |
|---|---|---|---|---|---|
| L1.1 | Contract crates | `leaxer-types` (Type/TypeExpr + text form + assignability/unification, ArchRegistry, ConstValue, ModelRef, NodeSpec/PortSpec/WidgetHint/ImplSpec/manifest structs), `leaxer-protocol` (§7 messages, framing codec sync+tokio), `xtask schema` emitting the four schemas and `_protocol.py` | — | M | Sonnet |
| L1.2 | Graph document and sessions | `leaxer-graph`: GraphDoc serde with extra-field preservation, ids, every `EditOp` with inverse, transactions, coalescing history, selection, validation + diagnostics, declarative migrations, fragments/paste, collapse/expand subgraph | L1.1 | L | Sonnet |
| L1.3 | Compiler | `leaxer-compile`: resolve, inline, modes, type check with arch binding, implicit-map lifting/fusion, regions, seeds + SeedState, constant folding hook, pruning incl. lazy ports, cache keys, placement | L1.2 | L | Opus |
| L1.4 | Std and flow nodes | `leaxer-std`: all Rust primitive specs + `RustNode` impls (wildcards with banks, ChaCha8, templates, math, compare, lists, switch), flow node specs (Map/Loop/If/Retry ports-from-body) | L1.3 | M | Sonnet |
| L1.5 | Engine facade and IPC | `leaxer-core` (LocalEngine, EngineApi, DocumentStore, config layering, approvals, events, recipes folder) and `leaxer-ipc` (socket/pipe server, IpcEngine, token, handover) | L1.4, L2.4 | M | Sonnet |
| L1.6 | MCP and CLI | `leaxer-mcp` (static + recipe tools, progress, cancellation, thumbnails, approvals) and `leaxer-app` subcommands (§10.3, Windows console attach); example graphs runnable headless | L1.5 | M | Sonnet |

### Lane 2 — Runtime (Rust)

| id | package | deliverable | needs | size | model |
|---|---|---|---|---|---|
| L2.1 | Environments | uv discovery, managed Python, environment grouping + generated project + lock/sync, short paths, env locks, `WorkerLaunch::Python` | L1.1 | M | Sonnet |
| L2.2 | Model registry | roots/config (`LEAXER_MODEL_DIRS`, `.leaxer-dev/config.toml`), scanner + watcher, safetensors and GGUF header parsers, detection table §12.3, SHA-256 hashing with cache, index persistence, query API | L1.1 | M | Sonnet |
| L2.3 | Worker supervisor | spawn with job object / pdeathsig, handshake, framed IO tasks, request routing, shm segments (POSIX + Windows) with ownership protocol, chunked/file transfer, ping, cancel/kill, crash/restart/backoff, idle shutdown, stderr capture | L2.1 | L | Opus |
| L2.4 | Scheduler, executor, caches, outputs | job queue, executor actor incl. regions, run-queue scoring, GPU lease + TrimVram/Prefetch, memory LRU + disk safetensors cache, output records + manifests + sidecars, PNG chunk reader, effects ledger | L1.3, L2.2, L2.3 | L | Opus |

### Lane 3 — Python SDK, worker and SDXL (Python)

| id | package | deliverable | needs | size | model |
|---|---|---|---|---|---|
| L3.1 | SDK and worker runtime | `leaxer` package: decorators → manifest, `check`, `run-node` fake host, fd redirection, framing, reader thread + executor, ValueStore, transfer (shm/chunk/file, tensor bundles, opaque registry), Context (progress/preview/cancel/noise), error mapping | L1.1 | L | Sonnet |
| L3.2 | Model manager and component loading | ModelManager (tiers, pinning, LRU, memory modes, group offload hook, ModelState), `leaxer_core/loading` (state-dict split, converters, meta init + assign), vendored configs/tokenizers (with licences), descriptors | L3.1 | M | Sonnet |
| L3.3 | Sampling core | discrete eps/v/v-ztsnr and flow model sampling, six schedulers, eight samplers, CPU noise + Brownian tree, CFG + rescale, conditioning entry averaging, inpaint blending, advanced slicing, preview matrices + fit tool, Sampler/SamplerAdvanced/SetFlowShift nodes | L3.2 | L | Opus |
| L3.4 | SDXL loaders, conditioning, latents | LoadCheckpoint (prediction detection), LoadVAE (decoder-only, FLUX AE), ClipSetLastLayer, prompt parser/weighting/BREAK/chunking, TextEncodeSDXL, Combine/Concat, EmptyLatent presets, LatentUpscale, VAE encode/decode (tiled), SetLatentNoiseMask, LatentBatch | L3.3 | L | Sonnet |
| L3.5 | LoRA engine | LDM→diffusers key map, te1/te2 mapping, LoRA/LoCon/LoHa/LoKr/DoRA math, merge-with-backup vs side-path hooks, stacking, LoadLoRA node; FLUX format mapping (kohya/XLabs/diffusers) | L3.4 | M | Sonnet |

### Lane 4 — FLUX, image and detailing (Python)

| id | package | deliverable | needs | size | model |
|---|---|---|---|---|---|
| L4.1 | FLUX weights | transformer loading bf16/fp8 (layerwise casting)/GGUF/NF4, CLIP-L + T5 (fp16/fp8/GGUF with GGUF linear swap), FLUX AE, vendored dev/schnell configs, memory modes; LoadDiffusionModel + LoadFluxTextEncoders nodes | L3.2 | L | Opus |
| L4.2 | FLUX conditioning and sampling glue | TextEncodeFlux, FluxGuidance, packing/ids, flow denoiser adapter for the diffusers transformer, resolution-dependent shift, RF ancestral, img2img and masked inpaint paths | L4.1, L3.3 | M | Sonnet |
| L4.3 | Image nodes | LoadImage (+mask), SaveImage (PNG chunks), PreviewImage, ImageScale (Lanczos), LoadUpscaleModel + UpscaleWithModel (spandrel, tiled), ImageCrop, ImageComposite blend modes, ApplyLUT (.cube), ColorAdjust (+curve), ImageBatch, Batch/List conversions | L3.1 | M | Sonnet |
| L4.4 | Masks, detection, detailing, tiled upscale | detect plugin (Detect, SamSegment) with its own manifest/lock, MaskGrow/Feather, SplitDetections, CropToMask, StitchCrops, FaceDetailer subgraph node, TiledUpscale with seam-fix modes; example graphs | L4.3, L3.4 | L | Sonnet |

### Lane 5 — UI (Rust)

| id | package | deliverable | needs | size | model |
|---|---|---|---|---|---|
| L5.1 | Tokens, theme, shell | `leaxer-tokens` (full §14.1 API with values), `xtask check-tokens`, theme bridge, fonts, window + dock layout with placeholder panels, actions/keymap, EngineBridge, persisted layout, breakpoints | — (L1.5 for live data) | M | Sonnet |
| L5.2 | Canvas core | CanvasElement, viewport/zoom with rem scaling, deterministic metrics, spatial index + culling, three LOD levels, sockets/wires/reroutes/frames painting, gesture FSM, hit testing, marquee, multi-drag, wire snapping to compatible ports, Esc semantics | L1.2, L5.1 | L | Opus |
| L5.3 | Node content | WidgetPool + all widget kinds (seed, model, file, image, color, curve, mask painter editor), SetInput coalescing, linked-input display, previews (RenderImage + drop_image), per-node progress/error states | L5.2 | L | Sonnet |
| L5.4 | Editing UX | add-node palette (incl. wire-drop filtering + auto-connect), copy/paste/duplicate/delete, undo/redo, context menus, subgraph body tabs + collapse/expand, frames commands, PNG/model/image drops | L5.3 | M | Sonnet |
| L5.5 | Panels and app mode | Outputs viewer/gallery + compare modes, Inspector, Queue, Model browser, Log console, App mode form + publish recipe, approvals UI; screenshot pass at ≈2000/≈900 px × 1.0/1.5 and fixes | L5.4, L1.5 | L | Sonnet |

### Validation and landing (one for the whole group)

| id | package | deliverable | needs | size | model |
|---|---|---|---|---|---|
| V.1 | End-to-end validation | Run every `examples/` graph from the GUI, `leaxer run` and an MCP session (attach and headless): SDXL v-pred + zero-terminal-SNR, kohya LoRA + LoCon stack, wildcards, hires fix, face detailer, tiled upscale, LUT, retry loop; FLUX dev fp8; FLUX schnell GGUF Q4_K_S with sequential offload and T5 on CPU; FLUX→SDXL mixed graph; cached re-run; cancel mid-sampling; kill a worker mid-run (job fails cleanly, next run restarts it); PNG drop restores the graph; UI captures at both widths and scale factors; 1000-node generated graph pans/zooms smoothly. Produce a gap list against every R§ item; each gap goes to a new package/agent; then one landing. | all | M | Opus |


---

## 19. Risks

- **Wire painting cost** at 1000+ nodes (per-frame tessellation of every visible Bézier). Mitigations in
  §14.3 (culling, LOD, cached polylines); if still heavy, wires move to a per-revision cached path set
  drawn only while the viewport is static.
- **Rem-scaled widgets** keep some fixed-pixel details (focus ring, paddings). Inside the widget LOD band
  this reads as slightly tighter/looser spacing, not breakage; below it, widgets are not drawn.
- **GPUI churn**: gpui-kit pins an exact GPUI version; upgrading gpui-kit can break the custom canvas
  element. The canvas touches a small, listed set of GPUI APIs (§17) to keep that surface narrow.
- **diffusers private helpers** (FLUX LoRA converters, GGUF internals) can change between releases;
  diffusers is pinned to 0.43.* and the touch points are isolated in two modules.
- **Quantised FLUX speed**: GGUF and fp8 dequantise per forward; LoRA side paths add matmuls. Expected
  to be in line with other tools that do the same; fp8 matmul kernels are an optional optimisation.
- **Numerical parity** for v-prediction + zero-terminal-SNR and for the samplers: the validation package
  compares results visually against known-good outputs of the same seeds/settings from another tool;
  differences in noise generation make pixel parity impossible by design (CPU noise).
- **Windows first-start latency** (antivirus scanning a fresh environment) can look like a hang; the UI
  must show worker start progress.
- **Licensing**: the detect plugin depends on AGPL-3.0 ultralytics; the core pack does not (see open
  questions).
- **Two engines on one machine** (headless MCP + GUI) is resolved by the handover protocol; if it proves
  fragile, the fallback is "GUI refuses to start while a headless engine runs and tells the user to stop
  the agent session".

## Open questions for the maintainers

1. Leaxer's own licence, and whether the AGPL-3.0 ultralytics dependency is acceptable in the bundled
   detect plugin (it is isolated in its own plugin; the alternative is shipping detection only as an
   optional download, or a non-AGPL detector).
2. Windows console behaviour: one GUI-subsystem `leaxer.exe` that attaches to the parent console for CLI
   subcommands (no console flash; `cmd.exe` prompt returns before output ends), or an additional tiny
   console-subsystem `leaxer-cli.exe` added by the installer.

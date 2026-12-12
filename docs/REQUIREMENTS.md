# Afterlab Graft — Product Requirements and Architecture Decisions

Status: accepted for the prototype.

## 1. What Graft is

A native desktop app for local generative media: a node-graph workflow tool for individuals and small
groups who each run it on their own hardware (primarily NVIDIA GPUs on Windows; Linux and macOS too).
A native Rust orchestrator and editor, with model execution in app-managed Python worker processes, so
new models can run on day 1 using their reference Python code. Drivable by AI agents through MCP.

## 2. Prototype scope

A native, polished prototype of the core loop that can run complex workflows with the right node
primitives:
- Author a graph in the native editor → compile/type-check → schedule → run in a supervised Python
  worker → live progress and previews → outputs with a manifest, cached re-runs. The same graph runs
  headless from the CLI and from an agent over MCP.
- A node library rich enough for real, complex SDXL-family and FLUX.1 (dev and schnell) workflows,
  including quantized FLUX weights and offloading (section 7).
- A polished native UI built on Graft's own design-token module (section 8).
- Windows-aware architecture; packaging/installers are out of scope for the prototype.
- Contracts must accommodate the product scope in section 3 without redesign, but those items are not
  implemented in the prototype.

## 3. Product scope (contracts must accommodate)

Further FLUX variants (Fill, Kontext, Redux, depth/canny) and newer image families; large video models with
audio (multi-ten-billion-parameter transformers plus large text encoders, heavy model swapping); TTS
(voice cloning, long-text chunking, dialogue, subtitles); image and video upscaling; lip sync; any future
media type. Native workers (ONNX, ncnn)
as alternative node implementations. A WSL2 worker for Linux-only model code on Windows. A
ComfyUI-compatible worker for community nodes. Recipes shared as one file (graph, app-mode form, model
hashes, download sources) with automatic model download. ComfyUI workflow import. Windows installer.

## 4. Architecture decisions

- Rust. UI on GPUI via **gpui-kit** (crates.io `gpui-kit` 0.13.x). Depend on `gpui-kit` only; it pins and
  re-exports GPUI (`gpui_kit::gpui`). gpui-kit provides dock layout, virtual lists, tables, forms,
  inputs, sliders, code editor, markdown and headless UI test windows; the node canvas is Graft's own.
- No server, no HTTP, no web frontend, no listening ports. One native binary; the UI calls the core
  crate directly.
- The core library owns the graph document, typed edit operations (add node, connect, set input, move,
  delete, group, …), undo/redo, validation and selection. The UI and the MCP server edit graphs only
  through these operations; the UI layer only draws and turns input into edit operations.
- Python workers are child processes owned and supervised by the app: framed msgpack over stdio (or a
  local pipe), no ports; spawned on demand, idle shutdown to free VRAM, crash → restart with the job
  failing cleanly.
- No PyO3 or Python bindings. The Python SDK is pure Python; the protocol is defined once in a schema.
- The app manages Python environments with uv (bundled in the product; the installed uv during
  development) and downloads uv-managed Python itself. Plugins ship lockfiles; compatible plugins share
  an environment; one worker per environment.
- Windows constraints: CUDA IPC is unavailable on Windows, so chains of GPU nodes stay in one worker
  (the scheduler co-locates loader → encode → sample → decode) and cross-worker data moves through shared
  memory, rarely. Short environment and model paths (MAX_PATH), Windows file locking (stop workers
  before updating environments), antivirus scanning, named pipes instead of Unix sockets. Credentials
  live in the OS keychain (Windows Credential Manager, Secret Service, macOS Keychain), never in graph files.
- Worker kinds in the protocol: python (implemented), native, wsl2, comfy-compat (declared only).
- Primitive and control nodes (numbers, strings, seeds, switches, templates, wildcards, math, lists,
  loops) run in Rust in-process, so graphs of primitives never start Python and the compiler can fold
  constants.
- Model files are referenced by content hash plus a friendly name and optional source. The Rust model
  registry indexes configured folders, hashes files with a cache keyed by path + size + mtime, and
  detects architecture from the safetensors header without loading weights. Model folders are
  configurable (including existing ComfyUI-style folder layouts, read-only).
- Plugins declare nodes statically in a manifest (names, versions, ports, types, defaults, widget hints)
  so the app lists and type-checks nodes without starting Python. The built-in node pack is an ordinary
  plugin using the public SDK.
- Plugins cannot inject UI code; they choose from app-provided widget kinds (slider, number, text,
  multiline prompt, select, toggle, seed, color, image, mask painter, curve, file/model picker). New media
  types are a plugin type + container format + one of the app's viewers; any node may output
  `File<mime>`, previewed when a viewer exists and otherwise opened with the system default app.

## 5. Graph format and types

- One file format for editor and engine. Node types are versioned (`pkg@1.2/Name`) with per-version
  migrations. Ports are named. Any input is a constant or a link. Layout data lives in a separate section
  the engine ignores.
- Subgraphs are functions with typed interfaces. Structured control flow: map, loop, if, and a retry loop
  (e.g. generate → QA check → new seed if rejected, give up after N).
- Parametric types: `Model<arch>`, `Clip<arch>`, `Vae<arch>`, `Conditioning<arch>`, `Latent<arch>`,
  `Image`, `Mask`, `Int`, `Float`, `String`, `Bool`, `Seed`, `List<T>`, `Opaque<"pkg.kind">`,
  `File<mime>`, `Audio`, `Video`. Wrong-architecture links are rejected while editing. Lists and batches
  are distinct; a node given a list where it expects one item maps over it.
- Compile: type check, dead-node pruning, constant folding, Merkle cache keys (node type + version +
  inputs + upstream keys). Content-addressed cache in memory and on disk. Seeds resolved by the core
  (fixed / random / increment) and recorded.
- Every output has a manifest: resolved graph, seeds, model hashes, plugin versions, worker environment.
  PNG outputs embed it so dropping a PNG back restores the workflow.
- Side-effect nodes (uploads, posts) are never cached, run only on final approved outputs and carry an
  idempotency key.
- Noise is generated on the CPU with an explicit generator so a seed gives the same composition on
  different GPUs.

## 6. Execution

- Resource-aware scheduler: nodes declare models and rough VRAM needs; workers report what is loaded;
  work is ordered to minimise model swaps; GPU chains are co-located in one worker.
- Worker model manager: LRU with pinning, offload tiers GPU → CPU → mmap, `models.use()` pins for a call;
  killing a worker is the fallback unload for uncooperative code.
- Per-step progress, live preview images during sampling (cheap latent → RGB approximation), reliable
  cancel, a job queue.

## 7. Prototype node library (SDXL family and FLUX.1)

Must handle real-world SDXL community checkpoints including Illustrious/NoobAI-style models,
**v-prediction with zero-terminal-SNR** checkpoints, **decoder-only VAEs**, and **LyCORIS LoCon** LoRAs.
Python unless marked Rust:
- Loaders: single-file SDXL checkpoint (detects eps vs v-pred/ztsnr), VAE (incl. decoder-only), LoRA
  (kohya and LyCORIS LoCon/LoHa; separate model/clip strength; stackable), upscale model (spandrel),
  clip skip / set last layer.
- Conditioning: SDXL text encode with both encoders and size/crop conditioning, ComfyUI/A1111-style
  weighting `(word:1.2)`, `[word]`, `BREAK`; conditioning combine/concat; negative prompts.
- Latent: empty latent (size presets), latent upscale, VAE encode/decode (tiled option), set latent noise
  mask (inpaint), batch.
- Sampling: sampler (seed, steps, cfg, sampler, scheduler, denoise) and advanced sampler (start/end step,
  add noise, return leftover noise); samplers euler, euler_ancestral, dpmpp_2m, dpmpp_2m_sde, dpmpp_sde,
  dpmpp_3m_sde, ddim, uni_pc; schedulers normal, karras, exponential, sgm_uniform, simple, beta; eps and
  v-prediction incl. zero-terminal-SNR; CFG rescale.
- Image: load, save (manifest embedded), preview, scale (to size / by factor, lanczos), upscale with model,
  crop, composite/blend, apply LUT (.cube), basic color adjust.
- Masks and detailing: detect (ultralytics bbox/segm models), SAM segment, grow/feather mask,
  crop-to-mask → inpaint → stitch back, and a convenience face detailer composed from those.
- Tiled upscale (Ultimate-SD-Upscale-style): upscale + tiled img2img with seam handling.
- Rust primitives: int, float, string, bool, seed (fixed/random/increment), string template/concat,
  wildcard / random choice from a bank (seeded, multi-line banks), switch/select, math, compare, list
  make/index/length, map over list, if, retry loop.
- FLUX.1 (dev and schnell): single-file transformer loading in bf16, fp8 (e4m3fn/e5m2) and GGUF (Q8_0,
  Q4_K_S, …), with on-the-fly NF4 as an option; text-encoder loaders for CLIP-L + T5-XXL (fp16, fp8, GGUF);
  the 16-channel FLUX autoencoder; FLUX text encode with distilled guidance as an input (no classic CFG
  for dev; schnell runs in ~4 steps without guidance); flow-matching sampling with resolution-dependent
  timestep shift, euler-family samplers and simple/beta/normal schedulers; img2img and masked inpaint;
  FLUX LoRA formats (kohya, XLabs, diffusers/ai-toolkit); memory modes for 8–16 GB cards (model CPU
  offload, sequential offload, encoders on CPU). Graphs may mix families (e.g. a FLUX base pass and an
  SDXL detail pass); the scheduler handles the model swaps.

Built on PyTorch with diffusers/transformers components (not monolithic pipelines), k-diffusion-style
samplers, spandrel and safetensors. Image quality and speed comparable to ComfyUI (SDPA attention, models
kept resident between runs).

## 8. UI

- One Rust design-token module is the single source for colors, the surface ladder, radii, spacing,
  sizes, elevation, type roles, state recipes, motion durations and a socket palette per data type
  (no raw hex, pixel or duration values elsewhere). Dark theme. Fonts: Inter (interface), Geist Mono
  (monospace).
- Node canvas: pan/zoom with real gpui-kit widgets inside nodes (zoom by scaling layout/rem; simplified
  level-of-detail drawing when zoomed out), Bézier wires coloured by socket type, hover/selection states,
  marquee selection, multi-select drag, wire dragging that snaps only to type-compatible ports, Esc
  cancels gestures, one explicit gesture state machine (drag widget vs drag node vs pan vs marquee),
  undo/redo, copy/paste, delete, an add-node search palette, reroute points, frames/groups, viewport
  culling for 1000+ nodes, live preview thumbnails in nodes, per-node progress and error states.
- Docked panels (gpui-kit dock): graph, output viewer/gallery with compare, inspector, queue, model
  browser, log console. App mode: a form generated from a graph's declared inputs and outputs.
- Polished at common sizes: window widths around 2000 px and 900 px, at 1.0 and 1.5 scale factors.

## 9. MCP and CLI

- `graft mcp` (stdio, Rust `rmcp`): attaches to a running app over a local socket / named pipe so agent
  edits appear live in the editor, otherwise runs the core headless. Tools: search_nodes, describe_node,
  get_graph, edit_graph (the same typed edit operations as the UI), validate_graph, run, job_status
  (progress notifications), get_outputs (inline thumbnails, paths for large media), list_models. Each
  published recipe (a graph with declared inputs) is exposed as its own typed tool. Risky actions
  (downloads, installs, side-effect nodes) require approval in the app.
- `graft run <graph.json>` runs a graph headless with the same core.

## 10. Engineering conventions

Conventional Commits; small coherent commits. Files generally under 700 lines. DRY, modular, secure by
default. Local development configuration (model folders, scratch outputs) lives in the gitignored
`.graft-dev/` directory or environment variables, never in tracked files.

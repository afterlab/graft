# Graft — Product Requirements and Architecture Decisions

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
ComfyUI-compatible worker for community nodes. Recipes shared as one file (graph, declared inputs and outputs, model
hashes, download sources) with automatic model download. ComfyUI workflow import. Windows installer.

## 4. Architecture decisions

- Rust. UI on GPUI via **gpui-kit** (crates.io `gpui-kit` 0.13.x). Depend on `gpui-kit` only; it pins and
  re-exports GPUI (`gpui_kit::gpui`). gpui-kit provides dock layout, virtual lists, tables, forms,
  inputs, sliders, code editor, markdown and headless UI test windows; the node canvas is Graft's own.
- No server, no HTTP, no web frontend, no listening ports. One native binary; the UI calls the core
  crate directly.
- The core library owns the graph document, typed edit operations (add node, connect, set input, move,
  delete, convert to subgraph, …), undo/redo, validation and selection. The UI and the MCP server edit graphs only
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
- Plugin developer experience: a developer guide with worked examples (an image node, a new model
  architecture, LoRA hooks and quantised variants); `graft plugin new <name>` scaffolds a plugin that
  runs as is; Reload Plugins (app action, `graft plugin reload`, an MCP tool) re-reads or regenerates
  manifests, restarts the affected workers, updates open graphs without restarting the app and reports
  manifest errors per plugin; plugins install from a git URL or a local path (`graft plugin add`, Window >
  Plugins) with a list of name, version, source, environment, node count and errors, plus update and
  remove, and unsafe plugin capabilities still go through the install approval (pickle model files
  themselves load with no approval); a porting checklist,
  usable as an agent skill, takes an official model repository to a native plugin and verifies it end to
  end over MCP.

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
- Portable workflows: a saved workflow moves between Linux and Windows unchanged. File inputs are stored
  relative to the document with forward slashes and a content hash, outside files are copied next to it,
  and validation reports missing or changed files with a Locate action. Export Workflow bundles the
  workflow with all its input files into one archive; File > Open accepts the bundle; `graft graph
  export` and `graft graph import` do the same from the CLI and MCP.
- Several workflows are open at once: each is its own engine document with its own undo history,
  selection and viewport. Node colour, lock and title live in the document.

## 6. Execution

- Resource-aware scheduler: nodes declare models and rough VRAM needs; workers report what is loaded;
  work is ordered to minimise model swaps; GPU chains are co-located in one worker.
- Worker model manager: LRU with pinning, offload tiers GPU → CPU → mmap, `models.use()` pins for a call;
  killing a worker is the fallback unload for uncooperative code.
- VRAM control, on top of the automatic manager: a Free VRAM node (passes any value through; offload to
  CPU, unload completely, or trim to a target amount of free memory; empties the CUDA cache; never
  cached; reports freed and remaining VRAM), an Unload Model node (drops exactly the connected model
  handles after their last consumer), and a `residency` option on every loader (auto, keep loaded,
  unload after use; keep loaded pins the model across runs). The engine streams model state (VRAM and
  RAM used and total, resident models with tier, size and pin state) and offers free VRAM, unload all
  and unload one model. The app shows live VRAM and RAM in the status bar, Run menu actions Free VRAM
  and Unload All Models, and a hover card of resident models with an unload button each. The scheduler
  still swaps automatically; these are overrides.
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

- ControlNet and IP-Adapter: control nodes (ControlNet incl. union models, IP-Adapter with CLIP vision,
  preprocessors) that apply to the sampler through one extension hook, with regions, so control can be
  scoped to part of the frame, stacked, and used in hires and tiled passes.
- Media nodes: load, preview and compare nodes for images, video, audio and text. Loader and preview
  nodes show their media inline on the node; compare nodes offer side by side, wipe, difference and
  onion-skin modes.
- Node categories are nested paths (for example `loaders/flux`, `image/upscale`, `control/controlnet`),
  the same across plugins. Categories stay lowercase ids in manifests; a manifest may give an optional
  display label per category, and otherwise the UI title-cases ids using a table of known terms
  (ControlNet, IP-Adapter, LoRA, VAE, FLUX, SDXL, CLIP). Ports take an optional display label for
  acronyms (VAE, CLIP, CFG, LoRA).

Built on PyTorch with diffusers/transformers components (not monolithic pipelines), k-diffusion-style
samplers, spandrel and safetensors. Image quality and speed comparable to ComfyUI (SDPA attention, models
kept resident between runs).

## 8. UI

- One Rust design-token module is the single source for colors, the surface ladder, radii, spacing,
  sizes, elevation, type roles, state recipes, motion durations and a socket palette per data type
  (no raw hex, pixel or duration values elsewhere). Dark theme. Fonts: Inter (interface), Geist Mono
  (monospace).
- Window layout, with no sidebars: a menu row, a row of workflow tabs, a full-width canvas, one bottom
  dock and a status bar. There are no left or right dock areas and no inspector or model-browser panel.
  - Menu row (title bar): the brand icon and the product name, then File, Edit, View, Window, Help (and
    Graph, Run menus where they help) left-aligned, and one run button at the far right whose state,
    tooltip and dropdown carry the run options (queue count, cancel while running). Nothing else sits in
    this row: no centred title, no panel toggles. At about 900 px the menus may collapse into one menu
    button.
  - Workflow tabs: a second row of folder tabs (the active tab joins the canvas below), one per open workflow, each showing the title, an
    unsaved-changes dot and a close button; a "+" tab starts a new workflow; middle-click closes, tabs
    reorder by dragging, an overflow menu serves crowded rows; Ctrl+Tab, Ctrl+W and Ctrl+T. Each tab is
    its own engine document with its own undo history and viewport. Opening a file or dropping a PNG
    opens a tab. Subgraph navigation is a breadcrumb at the top left of the canvas, not tabs.
  - Bottom dock: tabs Queue, Outputs (viewer and gallery with compare) and Log; collapsible, resizable and
    remembered between sessions; its toggle lives on the dock header.
  - Status bar: engine state, the running node and step (clicking the name pans to the node), GPU VRAM and
    RAM, and the queue count.
- Features that an inspector would hold live elsewhere: node inputs are edited inline on the node; errors
  show on the node with a one-click fix and "show in log"; run info (timings, cache hits, freed VRAM)
  shows in a node hover card and in Queue; the graph interface and Publish Recipe are a dialog in the
  Graph menu. Graft is node-only: a graph is never replaced by a generated form. The document's `interface` section and recipes
  stay, because MCP recipe tools and `graft run` overrides use them.
- Models: a model picker popover on loader nodes (badges, why-tooltip, hashing progress, search) and a
  Models dialog from the Window menu, where a model can be dragged onto the canvas to create a loader.
  Missing inputs and models show a Locate action on the node.
- Menus use a cascading grammar: submenus nest to any depth, items show their shortcuts, and an icon
  column aligns labels. File: New, Open, Open Recent, Save, Save As, Import workflow from PNG, Export
  Workflow, Quit. Edit: Undo, Redo, Cut, Copy, Paste, Duplicate, Delete, Select All, Find Node. View:
  zoom in, out and to fit, Grid, Snap to Grid, Wire Style, Minimap. Window: Models, Plugins, Reset
  Layout. Run: Run, Free VRAM, Unload All Models. Graph: interface and recipe dialog. The add-node menu
  and palette show the nested category tree with display labels.
- Node canvas: pan/zoom with real gpui-kit widgets inside nodes (zoom by scaling layout/rem; simplified
  level-of-detail drawing when zoomed out, with continuous fainter wires port to port at far zoom), a
  dotted grid that scales with zoom and fades out, snap to grid (node, frame and reroute moves, paste and
  duplicate placement; View > Snap to Grid, remembered), wires coloured by socket type in three
  styles (spline, angled with rounded corners, straight; chosen in View > Wire Style and remembered),
  hover/selection states, node drop shadows, marquee selection, multi-select drag, wire dragging that
  snaps only to type-compatible ports, Esc cancels gestures, one explicit gesture state machine (drag
  widget vs drag node vs pan vs marquee), undo/redo, copy/paste, delete, an add-node search palette,
  reroute points, frames and subgraphs, viewport culling for 1000+ nodes, live preview thumbnails and media in
  nodes, per-node progress and error states, and no layout shift when a node is hovered at compact zoom.
- Node header: title on the left, category (display label) right-aligned and muted. Port labels show
  display labels (VAE, CLIP, CFG, LoRA, IP-Adapter).
- Node colours and context menu: a node may carry a colour from the label-colour tokens (header tinted,
  body slightly), stored in the document. The context menu offers Rename, Lock (pins position; a locked
  node cannot be moved or deleted until unlocked, shown with a lock glyph), Mute, Bypass, Dissolve
  (delete the node and reconnect consumers to the producer of its first assignable input), Delete,
  Duplicate, Colour, Collapse, Copy and Paste; each is one undoable transaction. Reset to Defaults
  restores every constant input of the selected nodes to its manifest default in one undoable transaction
  (links, title, colour and lock untouched); each widget also has its own Reset, and changed values carry
  a subtle marker.
- Activity indicator: the node executing now has an accent outline or glow, a progress bar with steps
  (for example 12/28) and a preview where it has one; finished, cached, queued and errored nodes each look
  distinct; the status bar and Queue name the running node ("Sampler, step 12/28"), and an edge indicator
  points to it when it is off-screen.
- Minimap and zoom controls: a minimap overlay shows every node as a block in its colour, frames and the
  viewport; click or drag pans, scrolling zooms; it can be toggled in View and by shortcut and stays cheap
  at 1,200+ nodes. A floating zoom control (zoom out, percentage that resets to 100%, zoom in, Fit for
  all or the selection) mirrors the View menu. Neither covers the active-node edge indicator.
- Seed inputs offer a mode control (fixed, random, increment); Outputs selects the newest output of a
  finished run unless the user picked another.
- Polished at common sizes: window widths around 2000 px and 900 px, at 1.0 and 1.5 scale factors.

## 9. MCP and CLI

- `graft mcp` (stdio, Rust `rmcp`): attaches to a running app over a local socket / named pipe so agent
  edits appear live in the editor, otherwise runs the core headless. Tools: search_nodes, describe_node,
  get_graph, edit_graph (the same typed edit operations as the UI), validate_graph, run, job_status
  (progress notifications), get_outputs (inline thumbnails, paths for large media), list_models. Each
  published recipe (a graph with declared inputs) is exposed as its own typed tool. Plugin management
  (`reload_plugins`) and workflow bundles (`export_workflow`, `close_document`, `set_active_document`) are
  tools too. Risky actions
  (downloads, installs, side-effect nodes) require approval in the app.
- `graft run <graph.json>` runs a graph headless with the same core.

## 10. Engineering conventions

Conventional Commits; small coherent commits. Files generally under 700 lines. DRY, modular, secure by
default. Local development configuration (model folders, scratch outputs) lives in the gitignored
`.graft-dev/` directory or environment variables, never in tracked files.

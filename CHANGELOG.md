# Changelog

All notable changes to Graft are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [0.1.0] - unreleased

The first public version.

### Added

- Native node editor (GPUI): Add Node search, typed wires, subgraphs, frames, reroutes, workflow tabs, undo
  history, minimap, in-node image previews, and the Queue, Outputs, Models and Log panels.
- Graph engine with architecture-aware types, per-node memory and disk caching, and structured control flow
  (Map, Loop, If, Retry).
- Supervised Python workers with automatic setup: uv, a private Python 3.13 and a PyTorch build matched to the
  NVIDIA driver; memory modes, model offloading and Free VRAM.
- SDXL (eps, v-prediction, zero-terminal SNR) and FLUX.1 dev and schnell (bf16, fp8, GGUF); LoRA (kohya,
  LyCORIS LoCon, LoHa, LoKr, full diff, DoRA); ControlNet with Canny, depth, line art, soft edge, pose and tile
  preprocessors; IP-Adapter; hires fix, tiled upscale, model upscaling, inpainting, face detection, Segment
  Anything and detailing.
- Image utility, text, video and audio nodes (video and audio through ffmpeg).
- Model registry that reads file headers in your existing model folders (ComfyUI layout or flat), with hash
  checks and downloads of models that plugins declare.
- Workflow files (`.graft`), workflows embedded in output PNGs, and portable bundles.
- Command line: `run`, `validate`, `nodes`, `models`, `env`, `graph` and `plugin`.
- Plugins installed from git at exact commits, with a capability review, a version store and `plugins.lock`;
  a Python SDK and a scaffold (`graft plugin new`).
- MCP server (`graft mcp`) with 27 tools, approvals that only the user can grant, and workflows published as
  recipe tools.
- Linux build; Windows build cross-compiled from Linux.

### Added since the first public snapshot

- Edit > Preferences… (Ctrl+,): one window for folders and model folders, Python environments, the Hugging Face
  token and download folder, plugins, approvals, agents, media programs, canvas and keyboard shortcuts.
- Preferences > Approvals: Ask or Allow for plugin installs from git, model downloads, Python setup and agent
  actions, and the list of remembered approvals, each with Forget.
- Help > Connect an AI Agent (MCP)…: the command and a ready-to-paste configuration for Claude Code, Codex or any
  stdio client, with Copy; a switch that lets agents attach to the app; the status bar names the attached agent.
- A Python setup screen on first run: what will be downloaded, with sizes and a disk check, live progress per
  step, resume after a dropped connection, clear errors and Retry. Graft fetches a checksum-verified uv itself
  when none is installed.
- Examples and templates ask for a kind of model instead of a file name, and opening one fills each loader with
  an installed model of that kind.
- Graph > Validate, File > Open Recent and Find Node (Ctrl+F).
- Batch runs in the app: a floating Run widget in the canvas (drag it to any edge or corner, or View > Run
  Widget Position) with a Run count of 1 to 100 kept per workflow, Run Until Cancelled, batches grouped in
  the Queue with "run i of N" in the status bar. The CLI's `--count` and MCP's `count` take the same 1 to 100.
- Stop: while runs go the Run widget's button stops them (also Esc on the canvas, Ctrl+., Cancel in the Queue):
  the running job, whoever started it, the rest of a batch and Run Until Cancelled. Before, Cancel Run missed
  the running job after a second Run, a Run still being submitted, and jobs an agent or the command line started.
- Empty model pickers and an empty Models window show Graft's model folder, Open Folder and Add model folder….
- The Outputs panel shows each file's path with Show in folder.
- `graft env status` prints each environment's interpreter, and `graft env plan` names the package that keeps a
  plugin out of the shared environment.
- MCP progress notifications while a run or a recipe call waits.
- Graph > Align to Grid snaps the selection, or the whole graph, onto the canvas grid in one step.
- A `--count` from the command line or an agent's `count` shows in the app's Queue as one batch, like the app's
  own; `job_queued` events carry the batch.

### Changed

- Pickle model files (`.pt`, `.pth`, `.ckpt`, `.bin`) load like any other model file, with no approval.
- Installing a plugin asks one question; the capability review is shown in it as information.
- Your own runs perform side-effect nodes without asking; only an agent's runs ask.
- Window > Plugins installs the newest version with one Install button; Other version… lists tags and branches.
- Node titles are in Title Case, the Log uses words (Title Case levels, named sources), and media slots read "Drop
  an image here" with a filtered file dialog.
- Fit never zooms past 100 % and shows every node at every window size and scale.
- The Auto memory mode plans on the GPU's real free memory, so FLUX GGUF workflows run while other programs hold
  VRAM; FLUX text encoders move to the CPU when they do not fit.
- The `graft.utils` nodes that duplicated core nodes are merged into them (Crop and Scale into Crop Image and
  Scale Image, with an optional mask); search still finds them by their old names.
- Plugin code imports the SDK as `import graft as g`.
- Log sizes use decimal units everywhere.
- `flux-free-vram-sdxl` is laid out so a run fits without moving a node.
- The canvas: a darker flat background with a dot grid that fades towards the edges of the view, node cards
  and frames with larger rounded corners and a 3 px border, quieter zoom controls (Snap, Fit and the zoom
  percentage with a menu) and a flatter Run widget.
- Frames respect the grid: new, resized, fitted and grown frames land on whole grid cells whether Snap to Grid
  is on or off, and the grid, snap step and frame padding share one 25-unit cell; Snap to Grid (which moves
  nodes and frames by whole cells while dragging) is on by default; every shipped graph is aligned to the grid.
- VAE decode and encode stop between tiles and batch items when a run is cancelled.

### Fixed

- A copied or relocated binary reports "no built-in plugin packs found" with the folders it searched, instead of
  silently running with a few nodes.
- `graft run` reads relative `--set` and `--input` file paths from the current folder, takes a plain number for
  a Seed input, and prints text results; `graft <file>` opens the file in the app that is already running.
- Interface runs and recipe tools write their outputs; a recipe's seed defaults to `"random"` and its model input
  lists the installed models.
- Partial-denoise passes with Karras or exponential schedules on zero-terminal-SNR models start at the right
  noise level.
- The Queue no longer shows jobs running forever when many runs are queued.
- `graft plugin reload` rebuilds a manifest after a `pyproject.toml` change, and updating a pinned plugin is a
  note instead of an error.
- A model folder is not listed beside the file it holds, and the Models window titles generic files by folder.
- Convert to Subgraph orders the new inputs top to bottom, so wires do not cross.
- Entering and leaving a subgraph no longer marks a workflow modified.
- Free VRAM reports the memory it actually moved; Download in the Models window and Retry on the downloads card no
  longer ask twice.
- `graft graph from-png` refuses to overwrite an existing file, every command and flag has a help line, and
  piping output into `head` exits quietly.
- Graft never rewrites the manifest of a built-in pack in a checkout or an install, or of a configured plugin
  folder: a stale one is rebuilt into the data folder and used from there.
- A workflow opened by a relative path (`graft x.graft`, a forwarded open or a recent file) reads its relative
  input files from its own folder.
- Every workflow opened together (at launch or forwarded to the running app) is fitted to its content when its
  tab is first shown, not only the active one.
- Model fields cut a long model name from the start, so its end stays visible, on the card and at compact zoom.
- The Log's source tags read as names: a worker's output by what it serves, a node by its title.
- Face Detailer's labels fit its default width ("Min confidence" instead of a cut "Detection threshold").
- Add Node and the palette fold a category that holds a single node into its parent (Loaders > Checkpoint).
- The Queue names a run the same way wherever it started (app, command line, agent): the graph's title, else
  its file name.
- Preferences > Models says in one sentence when the OS keychain is not available; the error itself goes to the
  Log.
- An environment that was never built reads "not set up" after a failed build attempt, not "failed".

### Removed

- The approval for loading pickle model files and the approval for removing unused plugin versions.
- The second, per-capability consent when installing a plugin.
- The developer overlays (frame times, edit history) from the shipped app.

# Changelog

All notable changes to Graft are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- New Graft logo and app icon: the Current symbol in the Volt palette, in the title bar, About, start and setup
  screens, the program and installer icons, the AppImage (now with Graft's own desktop entry and every icon size
  from 16 to 512 pixels), a Setup.exe splash, and the README banner. The brand files and their usage rules are in
  `assets/brand`.

## [0.1.0-alpha.2] - 2026-12-14

### Fixed

- **Windows: the first-run setup failed at "Installer (uv)"** with "restarting the download file: Access is
  denied. (os error 5)", so Graft could not set up Python at all on Windows. Every download through Graft's
  own downloader (uv, models, plugin files) now opens its file in a way Windows allows to be restarted and
  resumed.
- **Windows: a machine with an NVIDIA GPU could get the CPU build of PyTorch** and show no VRAM in the status
  bar, when its `nvidia-smi` sits in Program Files\NVIDIA Corporation\NVSMI (older drivers) and not on the
  PATH. Graft now looks in System32 and there too, and the setup's Details say why the CPU build was chosen
  when no usable driver is found. The status bar also shows RAM on Windows before the first run.
- **Windows: every start warned that the built-in plugins' manifests were out of date** and rebuilt them after
  setup, because the package's Python files had Windows line endings. The package now ships them as committed,
  and plugins added from a local git repository are cloned the same way.
- **Windows: rebuilding a plugin manifest failed for user names outside the ANSI code page** (such as "Đorđe"
  or "张伟"): the SDK now runs in UTF-8 mode, as the workers do.
- **Windows: `graft plugin update` and `graft plugin remove` could fail with "Access is denied"**, or leave a
  half-deleted plugin, while the plugin's worker still had a file in its folder open. Its workers are now
  stopped first.
- **Windows: `graft plugin add --link` of a network folder** (a `\\server\share` path or a mapped network
  drive) without Developer Mode reported success and the plugin then failed to load. It now says to turn on
  Developer Mode or add the folder without `--link`.
- **Windows: recent files from 0.1.0-alpha.1 showed up twice** on the start screen after reopening them.
- **Setup on a machine without an NVIDIA GPU (or with an older driver) failed** with "conflicting indexes for
  package torch": the CPU build (and the older CUDA builds) of PyTorch now install.
- **Windows: fewer "file in use" failures.** Replacing, moving and deleting files and folders (downloads,
  the updated uv, model installs, plugin updates, the run cache, saved bundles, environment rebuilds) now
  waits briefly and tries again while an antivirus scanner or a process that has just stopped still holds the
  file.
- **Windows: no console windows** flash up while the setup runs uv or Graft runs git, nvidia-smi or Python.
- **Windows: `graft plugin add --link` works without Developer Mode** (it makes a folder junction when Windows
  refuses a symbolic link), and removing a linked plugin no longer fails with "Access is denied".
- **Windows: paths no longer start with `\\?\`** where Graft hands them on (the Python environments' project
  files, Show in Folder, Open, the agent configuration and recent files).

## [0.1.0-alpha.1] - 2026-12-14

The first public release of Graft: a native node editor, engine and command line for running image models on
your own machine. It is an alpha. File formats and the plugin SDK may still change before 1.0, the Windows
installer is not signed yet (SmartScreen asks before the first start), and it is tested mainly with NVIDIA GPUs.

### Added

- **Installers and updates.** A per-user `Setup.exe` for Windows (Start menu entry, uninstall from Settings,
  `.graft` files open in Graft) and a self-updating AppImage for Linux, both with everything Graft needs beside
  the program. Help > Check for Updates looks for a newer release, it downloads in the background and the
  status bar says when it is ready. Graft never updates while something runs: Restart to Update waits for the
  queue to empty, stops the Python workers, restarts into the new version and leaves your data folder
  (Python environments, models, plugins, settings) as it was.
- **A native node editor.** A GPU-drawn canvas with a dot grid that fades towards the edges, rounded node
  cards and frames, typed wires that refuse a wrong link while you edit, subgraphs, frames and reroutes,
  workflow tabs, undo history, a minimap and image previews inside the nodes. Add Node (Space, Shift+A, a
  double-click, or dropping a wire on empty canvas) searches every node; Find Node (Ctrl+F) finds one in the
  graph. Frames, Fit to Contents and Graph > Align to Grid keep to the grid, and Snap to Grid is on by default.
- **Runs.** A floating Run widget (drag it to any edge or corner) with a Run count of 1 to 100 per workflow
  and Run Until Cancelled; Stop, Esc on the canvas or Ctrl+. stops the running job, the rest of a batch and
  jobs an agent or the command line started. The Queue groups a batch, the status bar shows the node, step and
  "run i of N", Graph > Validate makes the checks Run makes without running, and the Outputs panel shows every
  image with its path and Show in folder.
- **Models.** SDXL checkpoints (eps, v-prediction and zero-terminal SNR, read from the file) and FLUX.1 dev and
  schnell from bf16, fp8 or GGUF files. LoRA in kohya, LyCORIS LoCon, LoHa, LoKr, full-diff and DoRA formats;
  ControlNet with Canny, depth, line art, soft edge, pose and tile preprocessors; IP-Adapter; hires fix, tiled
  upscale, model upscaling, inpainting, face detection, Segment Anything and detailing.
- **Your model folders as they are.** Graft reads file headers in a ComfyUI `models` folder or any other folder,
  never copies or moves a model, and checks hashes. The Models window lists what it found and the models
  plugins declare, with Download. Examples and templates ask for a kind of model, and opening one fills each
  loader with an installed model of that kind.
- **Python without the setup.** On first start a setup screen lists what it downloads (uv, a private Python 3.13,
  the PyTorch build that matches your NVIDIA driver, the packages of the built-in nodes) with sizes and a disk
  check, shows live progress, resumes after a dropped connection and offers Retry. Models stay loaded between
  runs, results are cached per node, and memory modes, offloading and a Free VRAM node fit large workflows
  on smaller cards; the Auto mode plans on the GPU's real free memory.
- **More nodes.** Image adjustments, effects and transforms, text and prompt tools, control flow (Map, Loop, If,
  Retry), and video and audio nodes that load, trim, preview, compare and save media through ffmpeg.
- **Workflows you can share.** `.graft` files, the workflow inside every PNG Graft saves (drop the PNG on the
  window to get the graph back), portable bundles with their plugin sources, a start screen with templates and
  example workflows for SDXL and FLUX.
- **Preferences (Ctrl+,).** Folders and model folders, Python environments, the Hugging Face token (kept in the
  OS keychain), plugins, approvals, agents, media programs, the canvas and keyboard shortcuts in one window.
- **A command line.** `graft run` and `graft validate` run and check the same workflows headless (`--set`,
  `--input`, `--count`, JSON events), with `nodes`, `models`, `env`, `graph` and `plugin` commands beside
  them. `graft <file>` opens a workflow in the app that is already running.
- **Plugins from git.** Install nodes from any git repository at an exact commit after a review of what the
  plugin can do (Window > Plugins or `graft plugin add`); versions are tags, `plugins.lock` records them, and
  workflows record the commit of every plugin they use. Plugins are Python, written against a small SDK
  (`import graft as g`), and `graft plugin new` scaffolds one that runs as it is.
- **Agents over MCP.** `graft mcp` gives AI agents 27 tools for the node catalog, documents, runs, models and
  plugins, with progress notifications; with the app open, an agent's edits appear live on the canvas.
  Downloads, installs and other risky actions wait for your approval (Preferences > Approvals), and Help >
  Connect an AI Agent (MCP) shows a ready-to-paste configuration for Claude Code, Codex or any stdio client.
  Workflows can be published as recipe tools of their own.

[Unreleased]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.2...HEAD
[0.1.0-alpha.2]: https://github.com/afterlab/graft/compare/v0.1.0-alpha.1...v0.1.0-alpha.2
[0.1.0-alpha.1]: https://github.com/afterlab/graft/releases/tag/v0.1.0-alpha.1

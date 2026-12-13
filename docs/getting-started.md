# Getting started

This page takes you from a clean machine to a first image: build Graft, let it set up Python, point it at
your models and run an example workflow, first in the app and then from the command line.

## What you need

- **Linux** (x86_64, Wayland or X11) with a Vulkan driver. Windows builds exist but are cross-compiled from
  Linux; see [Building](building.md#windows).
- **An NVIDIA GPU** for the model nodes. Graft picks a memory mode from the free VRAM and can offload models
  to system memory, and FLUX runs from GGUF or fp8 weights, so smaller cards work at some cost in speed. Nodes
  that do not need a GPU (image, text and media utilities) run on the CPU.
- **Rust** through [rustup](https://rustup.rs). The repository pins the toolchain in `rust-toolchain.toml`,
  so rustup installs the right version on the first build.
- **git** and a C compiler.
- **ffmpeg** on `PATH`, only for the video and audio nodes.

You do not need Python. Graft downloads [uv](https://github.com/astral-sh/uv), a private Python 3.13 and
PyTorch into its own data folder, and never touches a Python installed on the system.

## Build

```sh
git clone https://github.com/afterlab/graft.git
cd graft
cargo build --release -p graft
```

The binary is `target/release/graft`. It finds the built-in node packs in the checkout it was built from, so
keep the checkout where it is. The rest of the docs call it `graft`; put it on your `PATH` for the current
shell with:

```sh
export PATH="$PWD/target/release:$PATH"
```

## First run

Start the app:

```sh
graft
```

The first launch offers **Python setup**. The dialog lists what will be downloaded (uv, Python, a PyTorch
build matched to your NVIDIA driver, and the packages of the built-in nodes), the sizes and the free disk
space. Choose **Set up** and keep working while it runs in the background; progress shows in the
status bar.
You can open it again from Window > Python Setup (Ctrl+Shift+P).

The same setup runs from a terminal. `plan` shows what it would download without downloading anything, and
`sync` does it:

```sh
graft env plan
graft env sync
graft env status
```

## Tell Graft where your models are

Graft reads model files where they already are; it never copies or moves them. In the app, add each folder in
Edit > Preferences… > General > Model folders (type the path or Browse…, then Add Folder). Or create
`~/.config/graft/config.toml` with one `[[models.roots]]` table per folder:

```toml
[[models.roots]]
path = "/path/to/ComfyUI/models"
```

A ComfyUI `models` folder works as it is (`checkpoints/`, `loras/`, `vae/`, `diffusion_models/`,
`text_encoders/`, ...). Then index the folders and look at what Graft found:

```sh
graft models scan
graft models list
```

Each line shows the file, the kind and architecture Graft detected from the file header, and the size. A file
Graft cannot run is listed as `unsupported` with the reason. [Models](models.md) has the details.

## Run an example in the app

1. File > Open (Ctrl+O) and pick `examples/sdxl-basic.graft` from the checkout. (The start screen, Help > Welcome,
   also offers ready-made templates.)
2. The examples ask for a kind of model, not a file: opening one fills each loader with an installed file of
   that kind. Click a loader's field to pick another.
3. Run (Ctrl+Enter, or the play button of the Run widget at the bottom of the canvas).

Progress shows on the nodes and in the Queue panel at the bottom. The image appears inside the Save image
node and in the Outputs panel, and the file is written to `~/.local/share/graft/outputs/`. Every PNG Graft
saves carries the workflow that made it: drop it on the window, or use File > Import Workflow from PNG, to get
the graph back.

<p align="center">
  <img src="images/sdxl-basic.jpg" alt="The SDXL basic example after a run, with the generated image inside the Save Image node">
</p>

Building your own graph: press Space (or Shift+A, or double-click the canvas) to open **Add Node**, then type
to search. Dropping a wire from an output on an empty spot opens Add Node too, and the node you pick is connected. F fits the
view to the graph.

<p align="center">
  <img src="images/add-node-search.jpg" alt="The Add Node menu filtered by the word upscale">
</p>

## Run it from the command line

`graft validate` checks a workflow without running it, and `graft run` runs it headless. `--set` changes one
input of one node (`node:port=value`, the value as JSON). Here it picks the checkpoint by the name
`graft models list` shows for it:

```sh
graft validate examples/sdxl-basic.graft
graft run examples/sdxl-basic.graft --set 'n_ckpt:ckpt={"name": "checkpoints/my-sdxl-model.safetensors", "kind": "checkpoint"}'
```

`graft run` prints each node's progress and, at the end, the paths of the files it saved and the text of text
results (Preview Text). When the app is
open, the same command sends the job to the app's queue instead, and the result shows in its Outputs panel.

## Next

- [Models](models.md): supported families, folders, downloads.
- [Workflows](workflows.md): the `.graft` format, inputs, bundles, running workflows from scripts.
- [Nodes](nodes.md): every built-in node by category.
- [MCP and agents](mcp.md): let an AI agent build and run workflows.
- [Plugins](plugins.md): install nodes from git, or write your own.

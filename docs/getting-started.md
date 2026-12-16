# Getting started

This page takes you from a clean machine to a first image: install Graft, let it set up Python, point it at your
models and run an example workflow, first in the app and then from the command line.

## What you need

- **64-bit Windows 10 or 11, or 64-bit Linux** (Wayland or X11) with a Vulkan driver.
- **An NVIDIA GPU** for the model nodes. Graft picks a memory mode from the free VRAM and can offload models
  to system memory, and FLUX runs from GGUF or fp8 weights, so smaller cards work at some cost in speed. Nodes
  that do not need a GPU (image, text and media utilities) run on the CPU.
- **ffmpeg** on `PATH`, only for the video and audio nodes.

You do not need Python. Graft downloads [uv](https://github.com/astral-sh/uv), a private Python 3.13 and
PyTorch into its own data folder, and never touches a Python installed on the system.

## Install

Download the installer for your system from the [latest release](https://github.com/afterlab/graft/releases).

- **Windows:** run `graft-app-win-Setup.exe`. It installs Graft for your user (no administrator rights) in
  `%LOCALAPPDATA%\graft-app`, adds a Start menu entry, makes `.graft` files open in Graft and starts it. The alpha
  is not code-signed yet: when SmartScreen says "Windows protected your PC", choose **More info**, then
  **Run anyway**. Uninstall from Settings > Apps > Installed apps.
- **Linux:** `graft-app.AppImage` is the whole program in one file. Make it executable and start it:

  ```sh
  chmod +x graft-app.AppImage
  ./graft-app.AppImage
  ```

  It needs FUSE 2, like most AppImages (`libfuse2` on Debian and Ubuntu, `fuse2` on Arch, `fuse-libs` on
  Fedora), and runs on Ubuntu 22.04 and newer.

Both carry the built-in node packs, the Python SDK and the worker, and the example workflows, beside the
program. Installed copies update themselves ([Updates](#updates)). To build from source instead, see
[Building](building.md); a source build finds the same files in its checkout.

### The command line of an installed copy

The rest of the docs call the program `graft`. In an installed copy it is:

- **Windows:** `%LOCALAPPDATA%\graft-app\current\graft.exe`. Started from a terminal with a command, it prints
  to that terminal; started without one, it opens the app.
- **Linux:** the AppImage itself: `./graft-app.AppImage run workflow.graft`. An alias makes it `graft`:
  `alias graft="$HOME/Applications/graft-app.AppImage"` (with the path where you keep it).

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
Edit > Preferences… > Models > Model folders (Add Folder…, or type the path and press Enter). Or create
`~/.config/graft/config.toml` (`%APPDATA%\graft\config\config.toml` on Windows) with one `[[models.roots]]`
table per folder:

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

1. File > Open (Ctrl+O). On a fresh start it shows the shipped examples folder (beside the program, or
   `examples/` in a checkout): pick `sdxl-basic.graft`. (The start screen, Help > Welcome, also offers
   ready-made templates.)
2. The examples ask for a kind of model, not a file: opening one fills each loader with an installed file of
   that kind. Click a loader's field to pick another.
3. Run (Ctrl+Enter, or the play button of the Run widget at the bottom of the canvas).

Progress shows on the nodes and in the Queue, which opens under the canvas with the first job. The image appears
inside the Save image node and in Outputs, which opens at the right with the first one, and the file is written to the `outputs` folder of Graft's data folder
(`~/.local/share/graft/outputs/` on Linux, `%LOCALAPPDATA%\graft\data\outputs` on Windows). Every PNG Graft
saves carries the workflow that made it: drop it on the window, or use File > Import Workflow from PNG, to get
the graph back.

<p align="center">
  <img src="images/sdxl-basic.jpg" alt="The SDXL basic example after a run, with the generated image inside the Save Image node">
</p>

The window has three regions around the canvas, each closed until you need it: the Left Sidebar (Workflows and
Frames, Ctrl+B), the Bottom Panel (Queue and Log, Ctrl+J) and the Right Sidebar (Outputs and
Models, Ctrl+Alt+B). The buttons at
the two ends of the status bar open a panel, and close it when it is the one that shows. Drag the line between two
regions to resize them; Graft remembers sizes and what was open, and Window > Reset Layout brings the default back.

The Workflows panel lists your own workflows and projects first, then the templates and examples in one folded group for
each model family, and the technical tests at the end. A single click shows an entry in a preview tab that the next click
reuses, a double click opens it to stay ([workflow tabs](workflows.md#workflow-tabs)). Click a heading to open or fold a group: Graft remembers it. The
group of the workflow on screen is open, and the search box covers all of them, folded or not. Its + button adds a **project folder**: a folder
of workflows that keeps its outputs in its own `outputs` folder, which the Outputs panel also lists.

The Outputs panel shows the selected result in a box with its controls (Fit, 100 %, zoom for a picture; play, step and
scrub for a clip; play and scrub for a sound) and its name, size, date and seed, and the results as plain thumbnails
under it: click one to select it, right-click for its menu, drag the handle between the two to give either more room
(double-click it to reset). The folder icon in the panel header shows the file in its folder; the ⋮ menu has Open Files,
Refresh and a filter by kind. To get the workflow of a picture back, drop it on the canvas or use File > Import Workflow
from PNG. Press G in the viewer (or Guides and Scopes in its menu) for frame guides (safe
areas, thirds, format mattes, social-media interface zones) and scopes (histogram, waveform, vectorscope, pixel readout).
A picture's context menu offers **recipes**: ready-made follow-up workflows (upscale, vary, refine, face fix) that start from it.

The Models panel (Ctrl+5) is one list with one search: the models the workflow on screen needs and does not find, downloads,
the models loaded now (with Unload and Free VRAM), everything installed by kind, and what can be downloaded: starter models, or
any model by its Hugging Face, Civitai or https link. Click a model for its details, drag it onto the canvas to add its loader. The
number beside the Models button of the status bar is how many models the workflow on screen misses. [Models](models.md) has more.

Building your own graph: press Space (or Shift+A, or double-click the canvas) to open **Add Node**, then type
to search. Dropping a wire from an output on an empty spot opens Add Node too, and the node you pick is connected. F fits the
view to the graph.

<p align="center">
  <img src="images/add-node-search.jpg" alt="The Add Node menu filtered by the word upscale">
</p>

## Run it from the command line

`graft validate` checks a workflow without running it, and `graft run` runs it headless. The commands below
use a checkout's `examples/`; the shipped examples of an installed copy are in
`%LOCALAPPDATA%\graft-app\current\examples` on Windows and `~/.local/share/graft-app/<version>/examples` with
the AppImage (File > Open shows the folder). `--set` changes one
input of one node (`node:port=value`, the value as JSON). Here it picks the checkpoint by the name
`graft models list` shows for it:

```sh
graft validate examples/sdxl-basic.graft
graft run examples/sdxl-basic.graft --set 'n_ckpt:ckpt={"name": "checkpoints/my-sdxl-model.safetensors", "kind": "checkpoint"}'
```

`graft run` prints each node's progress and, at the end, the paths of the files it saved and the text of text
results (Preview Text). When the app is
open, the same command sends the job to the app's queue instead, and the result shows in its Outputs panel.

## Updates

An installed copy looks for a newer release shortly after it starts and every 12 hours while it runs, and
downloads it in the background. When it is ready, the status bar shows **Update … · Restart**; click it, or
Help > Check for Updates, to install it. Graft never updates while something runs: Restart waits for the queue
and a Python setup to finish, asks about unsaved work, stops the Python workers, then installs the update and
starts Graft again. The data folder (Python environments, models, plugins, settings) is never touched. Alpha
versions are normal releases. A copy built from source has no updates: Help > Check for Updates says that
they come with the installed app.

## Next

- [Models](models.md): supported families, folders, downloads.
- [Workflows](workflows.md): the `.graft` format, inputs, bundles, running workflows from scripts.
- [Nodes](nodes.md): every built-in node by category.
- [MCP and agents](mcp.md): let an AI agent build and run workflows.
- [Plugins](plugins.md): install nodes from git, or write your own.

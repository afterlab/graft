<p align="center">
  <img src="assets/banner.svg" alt="Graft: local image generation in a fast, native node graph" width="100%">
</p>

<p align="center">
  <a href="https://github.com/afterlab/graft/releases"><img src="https://shieldcn.dev/github/release/afterlab/graft.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="Latest release"></a>
  <a href="https://github.com/afterlab/graft/actions/workflows/release.yml"><img src="https://shieldcn.dev/github/ci/afterlab/graft.svg?workflow=release.yml&variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="Build"></a>
  <a href="LICENSE"><img src="https://shieldcn.dev/github/license/afterlab/graft.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="License"></a>
  <img src="https://shieldcn.dev/badge/platform-Windows%20%7C%20Linux-ffffff.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="Windows | Linux">
  <img src="https://shieldcn.dev/badge/GPU-NVIDIA-ffffff.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="NVIDIA GPU">
</p>

<p align="center">
  <a href="#install">Install</a>
  &nbsp;·&nbsp;
  <a href="docs/README.md">Documentation</a>
  &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
  &nbsp;·&nbsp;
  <a href="https://github.com/afterlab/graft/releases">Releases</a>
</p>

---

Graft runs image models on your own machine as node graphs. The editor, the engine and the command line are
native Rust, so the app starts at once and stays responsive with large graphs; the model code runs in Python
worker processes that Graft installs, starts and supervises itself, so there is no Python setup to manage. An
MCP server lets AI agents search the nodes, build workflows, run them and look at the results, under the same
rules as you. Today Graft runs SDXL and FLUX.1 with LoRA, ControlNet, IP-Adapter, upscaling and detailing.

<p align="center">
  <img src="docs/images/hero.jpg" alt="Graft after a run of the SDXL hires fix example: the base and hires images inside their Save Image nodes on the canvas, the floating Run button, and the Outputs panel showing a FLUX portrait of a lighthouse keeper with more outputs in its gallery">
</p>
<p align="center"><sub>The shipped example <code>sdxl-hires-fix</code> after a run, with both images in their Save Image nodes. The
Outputs panel below holds earlier runs of the FLUX and SDXL examples.</sub></p>

## What it does

- **A native node editor.** A GPU-drawn canvas with searchable Add Node, typed wires, subgraphs, frames,
  workflow tabs, undo history and image previews inside the nodes.
- **Typed graphs.** Ports carry the model family, so an SDXL model cannot be wired into a FLUX node: the link is
  refused while you edit instead of failing in the middle of a run.
- **SDXL and FLUX.1.** SDXL checkpoints (eps, v-prediction, zero-terminal SNR, detected from the file); FLUX dev
  and schnell from bf16, fp8 or GGUF files; LoRA in kohya, LyCORIS, LoHa, LoKr and DoRA formats; ControlNet with
  six preprocessors; IP-Adapter; hires fix, tiled upscale, inpainting and face detailing with detectors and
  Segment Anything.
- **Your model folders as they are.** Point Graft at a ComfyUI `models` folder or any other; it reads file
  headers to tell what each file is and never moves or copies a model.
- **Supervised Python workers.** First-run setup downloads uv, a private Python and the PyTorch build that matches
  your driver. Models stay loaded between runs, results are cached per node, and memory modes and a Free VRAM
  node let large workflows fit smaller cards.
- **Headless runs.** `graft run` and `graft validate` run the same workflows from scripts, with JSON events if you
  want them. Every saved PNG carries the workflow that made it.
- **Plugins from git.** Install nodes from any git repository at an exact commit, after a review of what the plugin
  can do. Plugins are Python, written against a small SDK; the built-in packs use the same SDK.
- **Agents over MCP.** 27 tools for the node catalog, documents, runs, models and plugins. Downloads, installs and
  other risky actions an agent asks for wait for your approval in the app (or follow Preferences > Approvals).
- **More nodes.** Image adjustments, effects and transforms, text and prompt tools, control flow (Map, Loop, If,
  Retry), and video and audio nodes (through ffmpeg) that load, trim, preview, compare and save media. There are no
  video or audio generation models yet.

## A look around

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/canvas.jpg" alt="The SDXL basic example on the canvas: rounded node cards over a dot grid that fades towards the edges, the generated image in the Save Image node, the floating Run button and the minimap">
      <br><sub><b>The canvas.</b> Typed wires, rounded cards over a fading dot grid, results inside the nodes and a Run
      button you can dock to any edge.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/outputs.jpg" alt="The Outputs panel showing a FLUX schnell image of a fox in the snow, with the gallery of earlier outputs on the right and Restore graph, Show in folder and Open with system app below">
      <br><sub><b>Outputs.</b> Every image of the session with its file, a gallery, compare modes, and Restore graph to get
      back the workflow that made it.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/models.jpg" alt="The Models window over the canvas, listing an SDXL checkpoint, FLUX diffusion models, text encoders and a VAE with their architecture, format, size and hash">
      <br><sub><b>Models.</b> What Graft found in your folders, read from the file headers: family, format, size and
      hash.</sub>
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/preferences.jpg" alt="Preferences open on Approvals: Ask or Allow for plugin installs from git, model downloads, Python setup and agent actions">
      <br><sub><b>Preferences.</b> Folders, Python, models, plugins, approvals, agents, media programs, the canvas and
      keyboard shortcuts in one window (Ctrl+,).</sub>
    </td>
  </tr>
</table>

## Install

Download the installer for your system from the [latest release](https://github.com/afterlab/graft/releases).
Each one carries everything Graft needs beside the program: the built-in node packs, the Python SDK and the
worker. Python itself and PyTorch are set up on the first start.

### Windows

1. Download **`graft-app-win-Setup.exe`** and run it. Graft installs for your user (no administrator rights),
   adds a Start menu entry, opens `.graft` files and starts.
2. To remove it, use Settings > Apps > Installed apps. Your data folder (`%LOCALAPPDATA%\graft`) stays.

> [!NOTE]
> This alpha is not code-signed yet, so Windows SmartScreen stops the installer with "Windows protected your PC".
> Choose **More info**, then **Run anyway**.

### Linux

Download **`graft-app.AppImage`**, make it executable and start it:

```sh
chmod +x graft-app.AppImage
./graft-app.AppImage
```

Like most AppImages it needs FUSE 2 (`libfuse2` on Debian and Ubuntu, `fuse2` on Arch, `fuse-libs` on Fedora).
It runs on Ubuntu 22.04 and newer, and on other distributions of that age or newer. The command line is
the same file:
`./graft-app.AppImage run workflow.graft`.

### What you need

- 64-bit Windows 10 or 11, or 64-bit Linux with Wayland or X11 and a Vulkan driver.
- An NVIDIA GPU with a current driver for the model nodes. Nodes that need no GPU (image, text and media
  utilities) run on the CPU.
- Disk space for the Python environment (the setup screen shows the sizes before it downloads) and your models.
- ffmpeg on `PATH`, only for the video and audio nodes.

To build Graft yourself, see [Building](docs/building.md).

## First run

The first start offers to set up Python: it lists what it will download (uv, Python 3.13, PyTorch for your
driver and the node packages) with sizes and a disk check, then runs in the background. Then tell Graft where
your models are: Edit > Preferences… > General > Model folders (Add Folder), or in `~/.config/graft/config.toml`
(`%APPDATA%\graft\config\config.toml` on Windows):

```toml
[[models.roots]]
path = "/path/to/ComfyUI/models"
```

[Models](docs/models.md) lists the supported families and folder layouts.

## Use

On a fresh start, File > Open (Ctrl+O) shows the shipped examples: open `sdxl-basic.graft` and it fills the
Load Checkpoint node with an installed SDXL checkpoint. Press Ctrl+Enter, or the Run button. Press Space on the canvas
to add nodes. Outputs appear in their nodes and in the Outputs panel, and are written to the `outputs` folder in
Graft's data folder (Preferences > General shows where).

The same workflows run headless; `--set` chooses a particular checkpoint:

```sh
graft run sdxl-basic.graft --set 'n_ckpt:ckpt={"name": "checkpoints/my-sdxl-model.safetensors", "kind": "checkpoint"}'
```

[Getting started](docs/getting-started.md) walks through all of this, with the command line of an installed copy;
[Workflows](docs/workflows.md) covers the `.graft` format, the command line and the examples.

## Updates

An installed Graft keeps itself up to date from GitHub Releases. Shortly after it starts (and every 12 hours
while it runs) it looks for a newer version and downloads it in the background; the status bar then shows
**Update … · Restart**. Click it, or Help > Check for Updates, to install it.

- Graft never updates while something runs: it waits for the queue (and a Python setup) to finish, asks about
  unsaved work, stops the Python workers, then installs the update and starts again.
- Your data folder is never touched: Python environments, downloaded models, plugins and settings stay as they
  are.
- Alpha versions follow the pre-releases. A copy built from source does not update itself; Help > Check for
  Updates says so.

## Plugins

```sh
graft plugin add github.com/afterlab/graft//examples/plugins/hello-image
graft plugin list
```

A plugin is a git repository (or a folder in one) with a Python package and a generated manifest; tags are
versions, and workflows record the exact commit of every plugin they use. `graft plugin new` scaffolds one that
runs as is. [Plugins](docs/plugins.md) covers installing, writing and sharing them, and
[Porting a model](docs/porting-a-model.md) is a checklist for bringing a new model family to Graft.

## Agents (MCP)

In the app, Help > Connect an AI Agent (MCP)… shows the command and a ready-to-paste configuration for Claude
Code, Codex or any stdio client, with Copy. By hand, register `graft mcp` with your MCP client, using the path of
your `graft` program (`graft.exe` in an installed Windows copy, the AppImage on Linux):

```json
{ "mcpServers": { "graft": { "command": "/path/to/graft", "args": ["mcp"] } } }
```

With the app open, the agent works on the same documents you see and its edits appear live on the canvas;
without it, the server runs the engine headless. [MCP and agents](docs/mcp.md) lists the tools, the approval
rules and how to publish a workflow as a tool of its own.

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Install, first run, models, the first image |
| [Models](docs/models.md) | Supported families, folders, pickle files, downloads, GPU memory |
| [Workflows](docs/workflows.md) | Types, the command line, PNG metadata, bundles, examples |
| [Nodes](docs/nodes.md) | Every built-in node, by category |
| [Plugins](docs/plugins.md) | Installing from git, writing nodes, environments, versions |
| [Porting a model](docs/porting-a-model.md) | Bringing a new model family to Graft, step by step |
| [MCP and agents](docs/mcp.md) | Connecting an agent, tools, approvals, recipes |
| [Building](docs/building.md) | Building from source, development checks, packages and releases |
| [Troubleshooting](docs/troubleshooting.md) | Paths, environment variables, common problems |

## Status

Graft is an alpha. The file formats and the plugin SDK may still change before 1.0, and it is developed and
tested mainly on Linux with NVIDIA GPUs; the Windows build is less tested. Expect rough edges, and please
[report them](https://github.com/afterlab/graft/issues).

## License

Graft is licensed under the [Apache License 2.0](LICENSE). Models you run with it keep their own licences.

## Credits

Parts of the `graft.utils` node pack are ported from
[isekai-comfy-node](https://github.com/isekai-sh/isekai-comfy-node) by isekai-sh (MIT, see
[its notice](python/plugins/graft-utils/NOTICE)). The sampler update rules follow
[k-diffusion](https://github.com/crowsonkb/k-diffusion) by Katherine Crowson (MIT). The UI is built on GPUI
through [gpui-kit](https://crates.io/crates/gpui-kit); upscaling models load through
[spandrel](https://github.com/chaiNNer-org/spandrel). Graft ships the [Inter](https://rsms.me/inter/) and
[Geist Mono](https://github.com/vercel/geist-font) fonts (SIL OFL 1.1) and [Phosphor](https://phosphoricons.com)
icons (MIT), and the tokenizer and config files of the CLIP, T5, SDXL and FLUX models with their licence files;
see [assets/README.md](assets/README.md) and `python/plugins/graft-core-nodes/src/graft_core/configs/`.

<p align="center">
  <img src="assets/banner.svg" alt="Graft: local image generation in a fast, native node graph" width="100%">
</p>

<p align="center">
  <a href="LICENSE"><img src="https://shieldcn.dev/github/license/afterlab/graft.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="License"></a>
  <img src="https://shieldcn.dev/badge/rust-1.100-ffffff.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="Rust 1.100">
  <img src="https://shieldcn.dev/badge/platform-Linux%20%7C%20Windows-ffffff.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="Linux | Windows">
  <img src="https://shieldcn.dev/badge/GPU-NVIDIA-ffffff.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="NVIDIA GPU">
  <img src="https://shieldcn.dev/badge/status-pre--release-ffffff.svg?variant=default&color=ffffff&labelColor=0a0a0b&labelTextColor=f2f2f2&font=geist-mono&split=true&size=sm" alt="Pre-release">
</p>

<p align="center">
  <a href="docs/README.md">Documentation</a>
  &nbsp;·&nbsp;
  <a href="#install">Install</a>
  &nbsp;·&nbsp;
  <a href="CHANGELOG.md">Changelog</a>
</p>

---

Graft runs image models on your own machine as node graphs. The editor, the engine and the command line are
native Rust, so the app starts at once and stays responsive with large graphs; the model code runs in Python
worker processes that Graft installs, starts and supervises itself, so there is no Python setup to manage. An
MCP server lets AI agents search the nodes, build workflows, run them and look at the results, under the same
rules as you. Today Graft runs SDXL and FLUX.1 with LoRA, ControlNet, IP-Adapter, upscaling and detailing.

<p align="center">
  <img src="docs/images/hero-flux-sdxl-refine.jpg" alt="The FLUX base pass with SDXL refine example after a run: the FLUX image and the refined image shown inside their Save Image nodes">
</p>
<p align="center"><sub>The shipped example <code>flux-free-vram-sdxl</code> after a run in the app: a FLUX dev base pass, Free VRAM,
then an SDXL img2img refine, with live previews in the samplers and both results in their Save Image nodes.</sub></p>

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

## Install

There are no prebuilt releases yet; build from source. On Linux you need [rustup](https://rustup.rs), git, a C
compiler, a Vulkan driver and an NVIDIA GPU for the model nodes:

```sh
git clone https://github.com/afterlab/graft.git
cd graft
cargo build --release -p graft
export PATH="$PWD/target/release:$PATH"
```

The toolchain version is pinned in `rust-toolchain.toml`. Windows builds are cross-compiled from Linux; see
[Building](docs/building.md#windows).

## First run

```sh
graft
```

The first launch offers to set up Python: it lists what it will download (uv, Python 3.13, PyTorch for your
driver and the node packages) with sizes and a disk check, then runs in the background. `graft env sync` does the
same from a terminal. Then tell Graft where your models are: Edit > Preferences… > General > Model folders
(Add Folder), or in `~/.config/graft/config.toml`:

```toml
[[models.roots]]
path = "/path/to/ComfyUI/models"
```

[Models](docs/models.md) lists the supported families and folder layouts.

## Use

Open `examples/sdxl-basic.graft` (File > Open); it fills the Load Checkpoint node with an installed SDXL
checkpoint. Press Ctrl+Enter. Press Space on the canvas to add nodes. Outputs appear in their nodes and in the Outputs panel, and
are written to `~/.local/share/graft/outputs`.

<p align="center">
  <img src="docs/images/add-node-menu.jpg" alt="The Add Node menu open on the SDXL basic example, listing node categories">
</p>

The same workflow runs headless; `--set` chooses a particular checkpoint:

```sh
graft run examples/sdxl-basic.graft --set 'n_ckpt:ckpt={"name": "checkpoints/my-sdxl-model.safetensors", "kind": "checkpoint"}'
```

[Getting started](docs/getting-started.md) walks through all of this; [Workflows](docs/workflows.md) covers the
`.graft` format, the command line and the examples.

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
Code, Codex or any stdio client, with Copy. By hand, register `graft mcp` with your MCP client:

```json
{ "mcpServers": { "graft": { "command": "/path/to/graft/target/release/graft", "args": ["mcp"] } } }
```

With the app open, the agent works on the same documents you see and its edits appear live on the canvas;
without it, the server runs the engine headless. [MCP and agents](docs/mcp.md) lists the tools, the approval
rules and how to publish a workflow as a tool of its own.

## Documentation

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Build, first run, models, the first image |
| [Models](docs/models.md) | Supported families, folders, pickle files, downloads, GPU memory |
| [Workflows](docs/workflows.md) | Types, the command line, PNG metadata, bundles, examples |
| [Nodes](docs/nodes.md) | Every built-in node, by category |
| [Plugins](docs/plugins.md) | Installing from git, writing nodes, environments, versions |
| [Porting a model](docs/porting-a-model.md) | Bringing a new model family to Graft, step by step |
| [MCP and agents](docs/mcp.md) | Connecting an agent, tools, approvals, recipes |
| [Building](docs/building.md) | Linux, development checks, Windows cross-compile |
| [Troubleshooting](docs/troubleshooting.md) | Paths, environment variables, common problems |

## Status

Graft is early, pre-release software. There are no binary releases, the file formats and the plugin SDK may still
change before 1.0, and it is developed and tested mainly on Linux with NVIDIA GPUs; the Windows build is
cross-compiled and less tested. Expect rough edges, and please report them.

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

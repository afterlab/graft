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

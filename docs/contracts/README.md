# Graft contracts

These documents specify the interfaces between Graft's parts exactly: data formats, protocols, the plugin
surface and the command line. They are the reference for contributors and plugin authors; the user guides are
one level up, in [docs/](../README.md).

| Contract | Document | Normative code |
|---|---|---|
| Type system, values, model detection | [types.md](types.md) | `crates/graft-types` |
| Graph document format (+ two complete examples) | [graph-format.md](graph-format.md), [examples/](examples/) | `crates/graft-graph/src/doc.rs`, `protocol/graph.schema.json` |
| Core public Rust API: sessions, edit ops, undo, selection, validation, compile, cache keys, run, events, outputs | [core-api.md](core-api.md) | `crates/graft-graph`, `crates/graft-compile`, `crates/graft-engine`, `crates/graft-core` |
| Worker protocol: framing, messages, values, shared memory | [worker-protocol.md](worker-protocol.md) | `crates/graft-protocol`, `protocol/worker.schema.json` |
| Plugin manifest | [plugin-manifest.md](plugin-manifest.md) | `crates/graft-types/src/spec.rs`, `protocol/plugin-manifest.schema.json` |
| Python SDK surface | [python-sdk.md](python-sdk.md) | `python/graft-sdk`, `python/graft-worker` |
| Python node catalog | [node-catalog.md](node-catalog.md) | manifests generated from `python/plugins/*` |
| Control and media nodes, previews, compare | [control-media.md](control-media.md) | `python/plugins/graft-control`, `python/plugins/graft-media`, `crates/graft-ui/src/media` |
| Rust node catalog (primitives, control flow) | [std-nodes.md](std-nodes.md) | `crates/graft-std` |
| App IPC, MCP tools, CLI | [mcp-cli.md](mcp-cli.md) | `crates/graft-ipc`, `crates/graft-mcp`, `crates/graft` |
| Design-token module | [design-tokens.md](design-tokens.md) | `crates/graft-tokens` |

## Rules

1. **Code shapes are normative, prose is normative for semantics.** Where a struct appears in both, the Rust
   source wins on shape and these documents win on behaviour. A change to an interface edits the contract and the
   code in the same commit.
2. **Generated artefacts are committed**: `protocol/*.schema.json` (`cargo xtask schema`),
   `python/graft-worker/src/graft_worker/_protocol.py`, every plugin's `graft-plugin.json`
   (`python -m graft build-manifest <plugin>`, checked with `cargo xtask check-manifest <file>`).
3. **Versioned data.** Graph format, plugin manifest, worker protocol and app IPC each carry a version.
   Documents preserve unknown fields; messages ignore them; enums used on the wire have an `unknown`
   fallback where marked.
4. **No pickle across any boundary.** Pickle-based model files are read weights-only (no approval is
   asked); a file that holds anything else is refused with a message that names it.
5. **No raw design values outside `graft-tokens`** (`cargo xtask check-tokens`).
6. **Privacy.** Examples use placeholder model names (`sdxl-vpred.safetensors`) and `<models-dir>`; graphs and
   run manifests never record local paths.

## Room to grow

These are not built yet; each fits the current contracts without changing them:

| Item | Where it fits |
|---|---|
| FLUX Fill / Kontext / Redux / depth / canny | archs `flux1.fill`, `flux1.kontext`, … are registered; new loader and conditioning nodes in a plugin |
| Large video and audio models, heavy swapping | `Video`/`Audio` types and `ValueMeta` variants exist; `ModelCmd::Prefetch`, tiers and the swap-minimising scheduler cover multi-model jobs |
| TTS, lip sync, image and video upscaling, new media | plugin types + `File<mime>` outputs (the app picks the viewer by mime in `crates/graft-ui/src/viewer/route.rs`); `Opaque<…>` bundles |
| Native workers (ONNX, ncnn) | `WorkerKind::Native`, several `ImplSpec`s per node with a priority |
| WSL2 worker | `WorkerKind::Wsl2`, `Init.path_map`, `chunked`/`file` transfer |
| ComfyUI-compatible worker, workflow import | `WorkerKind::ComfyCompat`, `NodeSpec.comfy` aliases |
| Recipes as one file with automatic downloads | `meta.recipe`, `interface`, `banks` (embedded wildcard banks or hashed references), `ModelRef.sources`, `ApprovalKind::Download` |
| Windows installer | uv located via `GRAFT_UV` or bundled; short data paths; console handling in the binary |

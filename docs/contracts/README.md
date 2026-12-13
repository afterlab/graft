# Graft contracts

These documents fix every interface more than one build lane touches. They are binding for the
prototype build in [PLAN.md](../PLAN.md); [REQUIREMENTS.md](../REQUIREMENTS.md) ("R§n") is the source
they trace to.

| Contract | Document | Normative code |
|---|---|---|
| Type system, values, model detection | [types.md](types.md) | `crates/graft-types` |
| Graph document format (+ two complete examples) | [graph-format.md](graph-format.md), [examples/](examples/) | `crates/graft-graph/src/doc.rs`, `protocol/graph.schema.json` |
| Core public Rust API: sessions, edit ops, undo, selection, validation, compile, cache keys, run, events, outputs | [core-api.md](core-api.md) | `crates/graft-graph`, `crates/graft-compile`, `crates/graft-engine`, `crates/graft-core` |
| Worker protocol: framing, messages, values, shared memory | [worker-protocol.md](worker-protocol.md) | `crates/graft-protocol`, `protocol/worker.schema.json` |
| Plugin manifest | [plugin-manifest.md](plugin-manifest.md) | `crates/graft-types/src/spec.rs`, `protocol/plugin-manifest.schema.json` |
| Python SDK surface | [python-sdk.md](python-sdk.md) | `python/graft-sdk`, `python/graft-worker` |
| Python node catalog (every R§7 model node) | [node-catalog.md](node-catalog.md) | manifests generated from `python/plugins/*` |
| Rust node catalog (primitives, control flow) | [std-nodes.md](std-nodes.md) | `crates/graft-std` |
| App IPC, MCP tools, CLI | [mcp-cli.md](mcp-cli.md) | `crates/graft-ipc`, `crates/graft-mcp`, `crates/graft` |
| Design-token module | [design-tokens.md](design-tokens.md) | `crates/graft-tokens` |

Each contract is owned by the lane that owns its normative code ([PLAN.md §3](../PLAN.md)).

## Rules for everyone

1. **Code shapes are normative, prose is normative for semantics.** Where a struct appears in both,
   the Rust source wins on shape and these documents win on behaviour. A lane that needs a contract
   change edits the contract document and the Rust type in the same commit and names it in its lane
   notes; the integration package reconciles.
2. **Generated artefacts are committed**: `protocol/*.schema.json` (`cargo xtask schema`),
   `python/graft-worker/src/graft_worker/_protocol.py`, every plugin's `graft-plugin.json`
   (`python -m graft build-manifest <plugin>`, checked with `cargo xtask check-manifest <file>`).
3. **Versioned data.** Graph format, plugin manifest, worker protocol and app IPC each carry a version.
   Documents preserve unknown fields; messages ignore them; enums used on the wire have an `unknown`
   fallback where marked.
4. **No pickle across any boundary.** Pickle-based model files load like any other model file, with no
   approval (weights-only unpickling first where the file allows it).
5. **No raw design values outside `graft-tokens`** (`cargo xtask check-tokens`).
6. **Privacy.** Examples use placeholder model names (`sdxl-vpred.safetensors`) and `<models-dir>`.
   Local paths live in the gitignored `.graft-dev/` folder or environment variables.

## Product-scope accommodation (R§3)

Nothing below needs a contract change to add:

| R§3 item | Where it fits |
|---|---|
| FLUX Fill / Kontext / Redux / depth / canny | archs `flux1.fill`, `flux1.kontext`, … are registered now; new loader/conditioning nodes in a plugin |
| Large video + audio models, heavy swapping | `Video`/`Audio` types and `ValueMeta` variants exist; `ModelCmd::Prefetch`, tiers and the swap-minimising scheduler cover multi-model jobs |
| TTS, lip sync, image/video upscaling, new media | plugin types + `File<mime>` outputs + `viewer_for(mime)`; `Opaque<…>` bundles |
| Native workers (ONNX, ncnn) | `WorkerKind::Native`, multiple `ImplSpec`s per node with priority |
| WSL2 worker | `WorkerKind::Wsl2`, `Init.path_map`, `chunked`/`file` transfer |
| ComfyUI-compatible worker, workflow import | `WorkerKind::ComfyCompat`, `NodeSpec.comfy` aliases |
| Recipes as one file with auto-download | `meta.recipe`, `interface`, `banks` (embedded wildcard banks or hashed references), `ModelRef.sources`, `ApprovalKind::Download` |
| Windows installer | uv located via `GRAFT_UV` / bundled; short data paths; console handling in the binary |

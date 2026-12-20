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
| A step of the built-in assistant: conversation, tools, result | [assistant-step.md](assistant-step.md) | `python/plugins/graft-core-nodes/src/graft_core/assistant` |
| Plugin manifest | [plugin-manifest.md](plugin-manifest.md) | `crates/graft-types/src/spec.rs`, `protocol/plugin-manifest.schema.json` |
| Python SDK surface | [python-sdk.md](python-sdk.md) | `python/graft-sdk`, `python/graft-worker` |
| Python node catalog | [node-catalog.md](node-catalog.md) | manifests generated from `python/plugins/*` |
| Control and media nodes, previews, compare | [control-media.md](control-media.md) | `python/plugins/graft-control`, `python/plugins/graft-media`, `crates/graft-ui/src/media` |
| Rust node catalog (primitives, control flow) | [std-nodes.md](std-nodes.md) | `crates/graft-std` |
| App IPC, MCP tools, CLI | [mcp-cli.md](mcp-cli.md) | `crates/graft-ipc`, `crates/graft-mcp`, `crates/graft` |
| Design-token module | [design-tokens.md](design-tokens.md) | `crates/graft-tokens` |

## Compatibility in 0.1.x

0.1.0 freezes what plugins, workflows, scripts and agents build on. This is what Graft promises for every 0.1.x release, and what it does not.

**What a plugin can reach is promised, provisional or private**

| | What it is | In a later 0.1.x |
|---|---|---|
| **Promised** | the names in `graft.__all__`, and in `__all__` of each module of `graft_core.toolkit`, with the types their signatures name | stays as it is; we only add |
| **Provisional** | the names that `graft` and a toolkit module list in `PROVISIONAL`, and the values of Graft's own opaque types (`Opaque<graft.core.crop>`) | may change or go, and the changelog says so |
| **Private** | everything else: the modules the SDK is made of (`graft.memory`), `graft_worker`, the rest of `graft_core`, the other packs | may change without a word |

Provisional names are there to be used: hooks in the sampler, reading LoRA files, frame guides, reference pictures, ONNX models. They follow the models that
come out, and some of those will need them to change. [The table in the plugin guide](../plugins.md#what-a-plugin-may-import) lists them, `python -m graft check` names
those a plugin uses, and one that a new release breaks costs that plugin only.

**What stays the same in 0.1.x**

- **Plugins.** A plugin built with SDK 0.1.0 that uses only promised names loads and runs in every 0.1.x release, unless
  its own dependency ranges exclude a package version Graft ships. It is then turned off, and Graft names the package and both
  versions ([how environments are shared](../plugins.md#environments)).
- **What we add** is a new name or an optional argument. Promised classes can gain fields and members, so a plugin reads them by name.
- **Functions a plugin hands to Graft** (a loader, a family's adapter, a VAE's `encode`) are called as in 0.1.0. An argument that a later
  0.1.x adds is passed by keyword, and only to a function that names it or takes `**kwargs`.
- **Workflows.** A workflow saved by any 0.1 release, alphas included, opens in every later 0.1.x and means the same. A node id, input, output
  or choice is renamed only with an alias. Any other change, a different default included, gets a new major node version and a
  migration.
- **Formats.** Manifest version 1 and graph version 1 stay readable.
- **Pictures.** An `Image` is `[B, H, W, 3]`. If a later 0.1.x has other forms, a port gets them only when it says that it takes them.
- **A check that gets stricter speaks to authors only:** `python -m graft check` refuses, and the app goes on loading what it loaded.

**Whose a name is**

- A name that a plugin registers (an architecture, a model kind, a loader, an opaque kind, a sampler hook, a text recipe, a cache and so on) starts with the plugin's name or
  its package's, or with an architecture it belongs to and then that name. Names without one, and all that start with `graft.`, belong to Graft, and a later 0.1.x may take any of them.
- When two plugins register one name for a loader, an opaque kind, a cache, a model family, a VAE, a text recipe or something in the sampler, the first one keeps it, and the second is turned off with a
  reason that names both. Graft's own packs come first.
- Every type name that is a longer word belongs to Graft: a later 0.1.x may add one (`Mesh`). A plugin's type variable is one capital letter,
  with digits when it needs more (`A`, `T2`), so a new type never changes what a plugin means. `Opaque<graft.secret>` is reserved.

**What we do not promise:** identical pixels or samples between releases, torch versions or GPUs; versions of packages in a
shared environment; what is provisional or private; what is inside a model that Graft loads for you (`load_llm` gives Graft's own object, and the
`transformers` module in it follows that library); opening a newer workflow in an older release.

**Deprecated names** keep working in all of 0.1.x. The SDK logs a notice once per plugin with the name to use instead. They can
go in 0.2.0, and the changelog lists each one. Deprecated nodes still run, but search no longer offers them.

CI holds every change to this: `tools/freeze.py` compares the SDK, the toolkit, the nodes, the formats, the command line, the MCP
tools and what both answer with the [snapshots](../../python/graft-worker/tests/compat/snapshots/README.md) of 0.1.0 (a provisional name is in a list of its own, so that a change is seen and written down), `test_compat.py` loads
[plugins built with earlier releases](../../python/graft-worker/tests/compat/README.md), and `alpha_workflows.rs` compiles
[workflows of every alpha](../../crates/graft-std/tests/fixtures/alphas/README.md) to the plan they had
([what to do when one fails](../building.md#when-the-freeze-check-fails)).

### Each surface, in one sentence

| Surface | In 0.1.x | Contract |
|---|---|---|
| Workflow files (`.graft`, graph version 1) | open in every later 0.1.x and mean the same; old names map to current ones, other changes come with a migration, and fields this Graft does not know are kept when it saves | [graph-format.md](graph-format.md) |
| Plugin manifest (version 1) | stays readable; a field a Graft does not know is ignored, and a value it does not know costs only the node or control that uses it, not the plugin | [plugin-manifest.md](plugin-manifest.md) |
| The SDK (`graft`) and the toolkit (`graft_core.toolkit`) | what is promised only gains names and optional arguments, and nothing of it is removed or changes meaning; what is provisional may change | [python-sdk.md](python-sdk.md) |
| Worker protocol (version 1.0) | is between Graft and its own worker, which ship together and which a plugin only meets through the SDK; a worker of another major version is refused, and unknown fields are ignored | [worker-protocol.md](worker-protocol.md) |
| Command line and MCP tool names | those of 0.1.0 keep their name and meaning, new ones are added, and what a command prints for people may change | [mcp-cli.md](mcp-cli.md) |
| What programs read: `--json`, MCP answers, exit codes, `python -m graft` and the keys of `[tool.graft]` | keep every field, value, number and key they have; new fields and events are added, so a reader skips what it does not know | [mcp-cli.md](mcp-cli.md) |
| Names that files and plugins hold: pack names, architectures, model kinds, opaque kinds, category paths, the stored form of a model, a file and a seed | stay, with the parent and the latent of an architecture, and the files a model rule recognises; they have no alias, so a better name comes beside the old one | [types.md](types.md) |

### A newer and an older Graft

| | A newer Graft meets something older | An older Graft meets something newer |
|---|---|---|
| **A plugin** | a plugin made with SDK 0.1.0 loads and runs (its manifest asks for `>=0.1.0, <0.2`, which every later 0.1.x fits), whatever versions its `uv.lock` has, unless its dependency ranges exclude a package version Graft ships or a provisional name it uses has changed; a name it uses that has a better one still works and is logged once | a plugin states the oldest Graft it works with: `build-manifest` writes the SDK it was built with, unless the author names an older one. Built with a newer one, or needing a plugin that is missing, it is turned off with the reason and the rest runs; in a plugin only the node or control this Graft cannot read is lost |
| **A workflow** | opens and means the same; a node, input, output or choice under an old name gets the current one (`migration.applied`, saved the next time), and an older major of a node is migrated | not promised. A file with a newer graph version is refused with a message; a node version that is not installed shows as `node.unknown` and its node does not run; fields it does not know stay in the file when it saves |

A plugin a workflow uses is recorded in it (source and commit), so opening it where the plugin is missing offers to install it.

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
| FLUX Fill, depth and canny models | archs `flux1.fill`, `flux1.depth` and `flux1.canny` are registered; new loader and conditioning nodes in a plugin |
| New kinds of media | plugin types + `File<mime>` outputs (the app picks the viewer by mime in `crates/graft-ui/src/viewer/route.rs`); `Opaque<…>` bundles |
| Native workers (ONNX, ncnn) | `WorkerKind::Native`, several `ImplSpec`s per node with a priority |
| WSL2 worker | `WorkerKind::Wsl2`, `Init.path_map`, `chunked`/`file` transfer |
| ComfyUI-compatible worker | `WorkerKind::ComfyCompat`, `NodeSpec.comfy` aliases |
| Recipes as one file with automatic downloads | `meta.recipe`, `interface`, `banks` (embedded wildcard banks or hashed references), `ModelRef.sources`, `ApprovalKind::Download` |
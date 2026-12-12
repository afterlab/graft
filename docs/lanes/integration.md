# Integration lane notes

## X1a: merge of the lanes

Merged in order: core (with workers), nodes-image (with nodes), mcp, cli-light, media, app (with app-panels), app-media, firstlight. The control lane is merged separately.

- Conflicts: the engine outputs file (kept the core side), the core plugin manifest and pyproject (kept the integration side, manifest rebuilt), the UI crate manifest (app dependencies plus the media block).
- Seams fixed: size tokens for the empty media slots and the compare width (the token check rejects token multiples); the media and detect plugins now declare the core pack and the worker they import; the registry hashes manifest nodes with sorted keys, as the SDK does, because the GUI toolkit turns on insertion-ordered JSON maps for the whole build and every plugin looked stale at startup.
- Checked: workspace build, schemas (no drift), every plugin manifest rebuilt and accepted, every example and template graph accepted, token check, `graft nodes list` without warnings, `graft validate` on the SDXL example, a diagnostic graph run headless, and the app started with the real engine.

## X3: runtime, SDK, protocol and VRAM control

- VRAM control: `graft.std` FreeVRAM (`utils/memory`, value passthrough; offload, unload or trim to a target free size; never cached, and the nodes after it keep their cache keys) and UnloadModel (unloads exactly the wired models once every other node using them has finished). Both run in the engine; Free VRAM waits for the GPU and logs the VRAM freed, free before and after and the models that moved, and both record run info for the node hover card (`JobSnapshot.info`).
- Residency: `residency` input (auto, keep loaded, unload after use) through the SDK helper `lx.residency_input()` / `lx.with_residency()`; Load checkpoint has it, the other loaders follow in the categories package. Kept models survive later runs, are skipped by Free VRAM and keep their worker from the idle shutdown; unload after use is done by the engine after the last node that used the models.
- Memory API for the app: `model_state` (VRAM, RAM, resident models with tier, size, in use and residency, pinned host memory), `free_vram`, `unload_all`, `unload_model`, and the `memory` event; `graft run --logs` prints the picture when it changes.
- Out of memory: `use(workspace=)` and an auto headroom of a quarter of the card move idle models off the GPU before a call; VAEDecode passes its activation estimate; auto picks gpu or sequential offload (joined models that do not fit together go sequential); the emulated card size also caps torch's allocator. Pinned host memory from group offloading is released on unload, hook removal and after every task, counted against the RAM budget, and diffusers group offloading pins per group.
- Worker and SDK: file values keep mime and metadata both ways (video and audio value metadata), approved pickle files reach nodes as `ctx.approved_models`, CUDA is initialised before the first task, `w.video()`, `w.audio()`, `w.text_file()`, `views.compare()`, `category_labels` in manifests and node specs, and the manifest hash no longer depends on declaration or import order (SDK, worker and registry).
- Checked with real runs: FLUX → Free VRAM → SDXL in each mode, Unload Model, the three residencies across two jobs, media outputs with size and duration, an approved custom detector, a CPU node first on a GPU worker, hash order with an out-of-order import, repeated sequential offload runs with flat memory, and 8 / 12 GiB emulated cards (SDXL hires with a 1344x1728 decode, FLUX GGUF) without an out-of-memory retry.

## X1b: merge of the control lane

- Merged the control lane (ControlNet and IP-Adapter for SDXL and FLUX.1, the three control example graphs, the worker-side hook stand-ins and the CT4 to CT6 gates) with the product names applied to everything it brought in.
- The duplicate `meta` field of the stub engine's output record (E0062) is resolved by keeping the one that carries mime, width and height.
- The control plugin manifest was rebuilt (8 nodes) and every plugin manifest, schema, example and template graph checks without drift or errors; `graft validate` accepts the three control examples (only missing-model warnings for the placeholder file names).

## X8b: plugin guide, porting checklist and a real port

- `docs/plugins.md`: the plugin developer guide (layout, the SDK decorators, types, widgets, context, errors, model
  manager, environments, manifest and registry rules) with three worked examples that run from `examples/plugins/`:
  `example.image` (Vignette) and `example.toy` (a new architecture with a registry rule, a ModelFile loader, the model
  manager's use(), step_callback progress, live previews, cancel, a LoRA carried in the descriptor and applied as a side
  path, and bf16 / fp8 / GGUF Q8_0 weights kept in their storage format; the weights come from a script).
- `docs/porting-a-model.md`: the porting checklist (scope, scaffold, environment, arch and types, registry rule, loader,
  model manager and offload, quantised variants, LoRA hooks, node split, previews and cancel, manifest, install from git,
  verification over MCP), each step with its check and an N/A rule; `docs/skills/port-a-model/SKILL.md` wraps it as an
  agent skill.
- Registry: plugins can declare header rules (`[[tool.graft.model_rules]]`, manifest `model_rules`) for files no built-in
  rule supports; the engine applies the loaded plugins' rules at start and after every reload and re-detects the files when
  they change (detection version 6).
- Worker: variadic inputs reach Python nodes as one list (Image batch failed at run time although the graph validated).
- Checked: every example plugin installed with `plugin add --link` and run with `graft run` (Vignette, toy basic, LoRA
  on and off, bf16 / fp8 / Q8_0, Ctrl-C cancel mid-sampling), previews and cancel through the fake host, and one port
  done by following the checklist: a CLIP zero-shot plugin built out of tree with `plugin new`, installed from its git
  repository with `plugin add`, run in the three memory modes, and verified over MCP with SDXL renders labelled
  correctly by the new nodes.

## X2: sampler extension hook, regions, SDXL preview colours

- Hook (contract control-media.md section 8): `graft_core/sampling/extensions.py` (`Region`, `SampleInfo`, `Extension`, `register`).
  `sample()` builds one extension per registered extras key on the entries, joins their model entries to the network's use (with the
  LoRA patch set), installs after the use is entered and restores in `finally` in reverse order; `Guided` asks every extension for
  its kwargs before every network call; the UNet adapter sums the down / mid residuals, the FLUX adapter sums the per-block ControlNet
  samples with `controlnet_blocks_repeat=False`; dict arguments merge. The FLUX transformer's own forward is untouched, so the IP-Adapter's
  third attention output path stays. `ModelSampling.percent_to_sigma` replaces the control plugin's local copy.
- Regions: Sampler and SamplerAdvanced 1.1 take an optional `region` (a crop); TiledUpscale passes every tile's padded rectangle; the
  FaceDetailer subgraph (1.1) links Crop to mask's crop to the Sampler. The control plugin's gate and worker stand-ins are removed and its
  gates drive the real Sampler.
- No extension = the old call: the SDXL basic example renders the same pixels before and after the hook.
- Checked with real runs: the three control examples through `graft run` (SDXL canny + depth + hires + face detail, SDXL IP-Adapter with a
  ControlNet, FLUX union ControlNet with the FLUX IP-Adapter under sequential offload) give the same pixels as the earlier stand-in runs;
  the control gate (one control, two stacked, hires 1.5x, tiled 2x with a tile ControlNet, face detail with and without the region, three
  memory modes with equal latents) the SDXL IP-Adapter gate (weight sweep, masks, with a ControlNet, three memory modes, plain render
  after the adapter renders equal to the baseline) and the FLUX IP-Adapter gate (with an XLabs canny ControlNet, plain render after the
  adapter renders equal to the baseline) on the real hook, with the same latents as on the stand-in. The FLUX gates' call timer passes
  the extensions' arguments through. The control gate's face section on the real hook, with the stand-in run's multi-face input and
  arguments, gives the same pixels as the stand-in run (max diff 0 for the region and no-region outputs).
- SDXL preview colours: a per-pixel map of the four SDXL channels cannot reach saturated reds (least squares pulls flat colours towards
  grey-brown). `preview_matrices.json` gains an optional `layers` convolution map (worker-protocol.md section 2) that the worker runs at
  latent resolution; the SDXL entry is a 3x3 conv to 16 channels, SiLU, 1x1 to RGB (643 numbers) next to its least-squares 4x3
  `factors`. `fit_preview` fits on 26 renders and holds out 2 renders and 12 renders of a second SDXL checkpoint: mean error 4.95/255 (the
  former colour-matched map 15.32, least squares 14.56) and 9.83 on the second checkpoint (17.17, 18.60); saturated reds' hue error +0.1
  and +1.9 degrees (former map +7.3 and +11.2) at the decode's saturation. The runtime PreviewLatent of the red-kimono render: 36.1
  (original matrix), 33.5 (colour-matched), 30.5/255 now, reds red. Saturated greens of the second checkpoint still preview olive.

## XU: utility node pack (graft.utils)

- `python/plugins/graft-utils` (plugin `graft.utils`, 29 nodes): text (Concatenate string, Dynamic string, Load text, Random line from file, Round robin, Tag selector), image blend and color (Blend images, Color adjust, Color ramp, Levels, Split toning), effects (Blur, Chromatic aberration, Color filter, Edge enhance, Glare, Grain, Invert, Pixelate, Posterize, Sharpen, Vignette), transforms with optional mask (Crop, Flip, Rotate, Scale, Transform, Translate) and Compress and save. Ported from an MIT-licensed pack (NOTICE, plugin README with the list of behaviour differences). The language-model and publishing nodes are not included.
- Round robin takes its position from a Seed input in increment mode; random choices and Grain take a Seed.
- The Add Node tree, palette tail and node header now use a node's own `category_labels` (graft-ui `display::category_of`).

## X6: node manifests, nested categories and node fixes

- Taxonomy (contract plugin-manifest.md section 3.1): every node of graft.std, graft.flow, graft.core, graft.detect, graft.control, graft.media, graft.utils and (development only) graft.diag has a nested lowercase category path from one shared tree (Loaders, Conditioning, Sampling, Latent, Image, Mask, Detail and Restore, Control, Video, Audio, Text and Prompts, Preview and Compare, Utilities; Diagnostics in development builds). Each plugin writes the same display labels in `[tool.graft.category_labels]`; the built-in plugins get theirs from `graft-std` (`manifest/taxonomy.rs`). No category holds more than 15 nodes directly.
- Search keywords: `NodeSpec.keywords` (SDK `node(keywords=[...])`) holds synonyms and the familiar ComfyUI names; registry search (`search_nodes`) and the palette match them and `comfy.class_type` like a title ("KSampler" finds Sampler, "CLIPTextEncode" Text encode (SDXL), "CheckpointLoaderSimple" Load checkpoint, "UltimateSDUpscale" Tiled upscale, "ControlNetApply" Apply ControlNet).
- Plugin subgraph nodes (FaceDetailer) take category, labels and keywords from their document's meta and are listed in Add Node and the palette (Detail and Restore).
- Port labels: acronym ports (VAE, CLIP, CLIP-L, T5, LoRA, CFG, SAM, IP-Adapter, ControlNet, LUT, FPS) carry `label` in the manifests.
- Residency: every model loader declares `lx.residency_input()` (checkpoint, VAE, LoRA, upscale model, FLUX diffusion model, FLUX text encoders, Apply ControlNet, Apply IP-Adapter with its CLIP vision encoder, the Depth / Line art / Soft edge / OpenPose annotators, Detect, SAM segment). The upscale model is an opaque value, so its node unloads it itself after use when the residency is `unload_after_use`.
- VAE decode: the whole-image workspace estimate goes to the model manager; when whole decode plus the VAE does not fit the card, the node decodes in tiles and says so in its log.
- Text encode (SDXL and FLUX) is `cache: disk`: a new process re-running the same prompts skips the encoders.
- `safe_prefix` (one implementation for Save image, Compress and save, Save video and audio) puts an underscore in front of Windows device names (CON, PRN, AUX, NUL, COM1-9, LPT1-9, with or without an extension) in every path segment.
- The media plugin uses the SDK's widget and compare-view helpers; `NodeHost.run(sink=)` replaces the gates' wrapper.
- Known: `examples/check_ports.py` takes the graft.std ports from std-nodes.md and does not parse the Free VRAM and Unload Model rows, so it reports `flux-free-vram-sdxl` as having an unknown node type (the graph itself passes `cargo xtask check-graph`).

## XG: Go-style plugin installs from git

- Identity, versions, store and lock: core-api.md section 7a; `requires.plugins` pins: graph-format.md section 2; CLI and MCP: mcp-cli.md; the author's and user's view: plugins.md "Sharing a plugin". Code: `graft-core/src/gitsrc/` (git path, ls-remote, resolution, store, lock), `local/gitplug.rs` (resolve, ask, fetch, activate), `local/requires.rs` (record on save, check, sync, vendoring), `plugin_git.rs` (the API types).
- Store plugins are loaded from `plugins.lock` only (`Config::plugin_roots`); the store keeps every fetched commit. Removing deactivates; nothing deletes store entries yet (there is no garbage collection).
- Consent: the CLI and the app resolve and ask, then send `AddPlugin.commit` with origin `cli` / `ui`; everything else (MCP `install_plugin` / `sync_plugins`, `update_plugin`) goes through the approval queue and is denied headless with the exact command.
- The app's Plugins window (Window > Plugins: Add from git, versions, confirmation with repository, folder, version, commit; Update, Pin, Remove; source, version and commit per plugin) and the missing-plugins prompt on opening a workflow live in `graft-ui/src/plugins/`. The X7 Plugins window was not in the integration branch when XG was built, so this is a minimal window kept in separate pieces (`window.rs` state and engine calls, `view.rs` rendering, `prompt.rs`, `shell.rs` wiring) for X7 to extend or fold into its own; it uses only `EngineApi` calls.
- The canvas now follows `PluginsChanged` (every open workflow retypes against the engine's registry), so nodes of a plugin installed at runtime draw at once.
- Known: a fresh data directory needs the plugin's Python environment built (a download, asked for) before a git plugin's nodes run; a vendored bundle carries the plugin source, not its environment.

## X10a: the full loop on real models (final integration build)

- Proven with real models and looked at: FLUX dev + LoRA, Free VRAM offload, SDXL refine three ways (built through the app's palette and wire drops and run with Ctrl+Enter; `graft run`; MCP headless and attached to the app with live edits, set_selection, progress and thumbnails); cancel (app button, MCP cancel_job, CLI Ctrl-C exit 3); worker SIGKILL mid-run (job fails with worker_crashed, the next run starts a new worker and succeeds); SDXL and FLUX ControlNet and IP-Adapter graphs; media load, inline preview and compare (image, video with audio, audio, text); save, move the folder twice, reopen with relative `inputs/`, run, export a bundle and run it from a fresh data directory (`graft graph import`); the setup window's "already set up" view (Ctrl+Shift+P opens it, Escape and Enter close it).
- Fixed on the way: MCP progress total grew mid-run (the job snapshot now lists every planned node at once); a moved workflow reused a cached output that named the old input path (cache entries whose files are gone are dropped); jobs of an untitled document were named "Untitled" and MCP-started jobs "Workflow" in the Queue; wire drops connected a port of another kind and Empty latent from a FLUX latent input had the wrong architecture; CLI sizes were binary units; the built-in packs' locks resolved to three environments instead of one.
- Known: editing `[tool.graft]` in a plugin's pyproject.toml is not seen by the manifest staleness check (it hashes the Python code only); `graft plugin reload <name>` picks it up. The gated download path with a real Hugging Face token was not exercised (only "already installed by sha256" and "gated, no token" were). Ctrl+S in an app whose session bus works opens the desktop portal's save dialog on the real desktop, so the nested test compositor needs the session bus disabled.

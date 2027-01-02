# Contract: Python SDK surface

**In 0.1.x:** the names in `graft.__all__` and in `__all__` of each module of `graft_core.toolkit` only gain company and optional arguments, so a plugin that uses only those keeps working. The names in `PROVISIONAL` beside them may change. The modules of the SDK (`graft.memory`), `graft_worker` and the rest of `graft_core` are private. ([the promise](README.md#compatibility-in-01x))

Code: `python/graft-sdk` (package `graft`, no runtime dependencies) and `python/graft-worker`
(package `graft_worker`, the process that runs nodes).

## 1. Declaring nodes

```python
import graft as g
from graft import In, Out

@g.node(
    id="Sampler", version="1.0", title="Sampler", category="sampling",
    type_params={"A": g.arch()},
    inputs=[
        In("model", "Model<A>"), In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True), In("latent", "Latent<A>"),
        In("seed", "Seed", default=g.seed("random"), widget=g.w.seed()),
        In("steps", "Int", default=28, min=1, max=200, widget=g.w.slider()),
        In("sampler", "String", default="euler", choices=["euler", "dpmpp_2m"]),
    ],
    outputs=[Out("latent", "Latent<A>")],
    device="gpu", models=["model"], chain=True, cache="disk",
)
def sampler(ctx: g.Context, *, model, positive, negative, latent, seed, steps, sampler) -> dict:
    ...
    return {"latent": result}
```

- The decorator only records a declaration (`graft.decl`); importing a plugin has no other side effects.
  The entry is `<module>:<function>`.
- Helpers: `g.arch(bound=None, from_input=…, from_model_file=…, from_input_or_model_file=(input, file))`, `g.tvar()`, `g.seed(mode, value)`,
  `g.w.<widget>(…)` (the closed widget set, including `g.w.video()`, `g.w.audio()`, `g.w.text_file(*extensions)`, `g.w.folder()`),
  `g.comfy(class_type, inputs, outputs, widgets)` (provisional), `In(..., requires=["encoder"])`, `In(..., regex="...")`, `Out(..., caps_from="vae", description="...")`, `Out(..., when={"keep": ["both", "shadows"]})` (provisional: the output is there only with these choices of the input),
  `In(..., variadic=(min, max))`, `node(..., require_any=[["image", "video"]])` (at least one input of each list is wired or set), `node(..., output_node=True, writes="session")` (since 0.1.6: this output node writes only temporary files, so a run that holds files performs it), `node(..., references=g.refs.slots(picture=["image_1", "image_2"], words={"picture": "Picture {n}"}), text_through={...}, names_in=[...])` (provisional: how names of assets in a prompt bring their files, [plugin-manifest.md §3.2](plugin-manifest.md)), `node(..., view=g.views.compare(a, b, media="image"|"video", mode_input=None))`
  (plugin-manifest.md §3), `node(..., category_labels={"io": "I/O"})`, `node(..., keywords=["KSampler"])` (search words, sorted and de-duplicated in the manifest).
- Renaming (plugins.md, "Changing a node"): `node(..., was=[old ids])`, `In(..., was=[old names], choices_were={old choice: current choice})`, `Out(..., was=[old names])`, with a minor version
  bump; anything else that changes what a saved workflow means is a new major with `migrations`. `graft.deprecated(old, new)` logs once per plugin that a
  name has a better one.
- Residency: every model loader declares `g.residency_input()` (advanced input `residency`: `auto |
  keep_loaded | unload_after_use`), stores the choice in its descriptors with `g.with_residency(descriptor,
  residency)` and passes it to `ctx.models.get(…, residency=residency)`. `auto`: the manager decides.
  `keep_loaded`: stays loaded across runs (never dropped from the worker or to `mmap`, skipped by Free VRAM and the
  scheduler's trim, off the accelerator only when a call cannot fit otherwise; its worker skips the idle shutdown);
  Unload model and Unload All Models still drop it. `unload_after_use`: the engine unloads the loader's models once the
  last node of the run that uses them has finished (also when the loader was a cache hit).
- Where a model runs: `g.module_device(module)` gives the `torch.device` a placed model, or a part of one, computes on; send
  its inputs there. Do not take it from a parameter (`next(module.parameters()).device`): between calls the blocks of a
  streamed model are on the CPU, all of them when little of the card is free, while it runs on the accelerator.
- Manifests list nodes ordered by id and hash them in that order (`manifest_hash`), so the order in which modules
  declare nodes, or in which a process imported them, never makes a manifest stale. `[tool.graft].category_labels`
  (category path or segment → display label) is written to the manifest, and the entries that apply to a node's
  category (its path prefixes and segments) are copied into the node's `category_labels`. `[[tool.graft.model_rules]]`
  (header rules for the model registry: kind, arch, tensors with shapes; `folder = true` with `config` and `files`
  for model folders) is written to the manifest's `model_rules` and `[[tool.graft.models]]` (models Graft downloads
  for the user, `graft.model_decl`) to its `models` ([plugin-manifest.md §2](plugin-manifest.md)).
  `python -m graft resolve-models <plugin>` prints a declared Hugging Face repo's files matching its patterns, with
  sizes and sha256 and the revision pinned to its commit, as TOML to paste. The developer guide is [docs/plugins.md](../plugins.md).
- Inputs arrive as keyword arguments: scalars as `int/float/str/bool`; `Seed` as `int` (resolved);
  `ModelFile` as `g.ModelFileRef(path, sha256, name, kind, arch)` and `ModelDir` as
  `g.ModelDirRef(path, sha256, name, kind, arch)` (the folder; `ref.file("tokenizer.json")`,
  `ref.config()`, `ref.shards()`; paths host-translated and long-path safe on Windows); tensors as the value classes below; lists as `list`; variadic ports as a list in
  index order. Return a dict keyed by output port name (only `want`ed outputs are required).
- `@g.opaque("graft.detect.detections")` registers a class with `to_bundle() -> (dict[str, Tensor], dict)`
  and `from_bundle(tensors, meta)` — the only way an opaque value crosses a process (no pickle). The
  kind is dotted lowercase and namespaced by the plugin; registering it twice for different classes is an
  error. The registry (`graft.opaque_registry`: `to_bundle(value)`, `from_bundle(kind, tensors, meta)`,
  `kind_of`, `lookup`, `opaque_classes`) validates every bundle: named tensors (anything with `shape` and
  `dtype`) plus plain JSON metadata, nothing else. The worker uses it to export and import opaque values.
- Errors (all `g.GraftError`, which a plugin may subclass through one of them): raise `g.UserError` (bad input), `g.Dependency` (missing optional dependency),
  `g.ModelLoadError` (unreadable or mismatching model file), `g.Unsupported` (valid request this
  implementation cannot serve); never catch `g.Cancelled`. The mapping to protocol error kinds is in
  [worker-protocol.md](worker-protocol.md).

## 1a. Declarations in code and module globs

Next to `@g.node`, a module may declare at import what `[tool.graft]` otherwise lists; the manifest builder merges them
after the pyproject entries for the plugin whose modules made them (an arch declared twice is an error):

| Call | Same as |
|---|---|
| `g.arch_spec(id, title, parent=None, latent={channels, downscale, size_step, max_pixels, kind, temporal, frames_rule, audio_rate, sample_rate, parts}, text_encoder=None, vae=False, sampling=None)` | `archs`; Empty latent offers the family when its latent is an image or a video, Load text encoder when `text_encoder` names the encoder its text slot reads (`qwen3_4b`), Load VAE when `vae` is set. `sampling` (provisional): the Sampler settings that fit its models, `{steps, cfg, sampler, scheduler, variants}` (plugin-manifest.md, `archs`); `graft_core.toolkit.family.fitting(defaults, variants)` makes it from a family's `SamplingDefaults` |
| `g.model_rule(kind, tensors=[{name, shape}], arch=, subtype=, capabilities=, prefixes=, description=, folder=, config=, files=)` | `[[tool.graft.model_rules]]` (None or -1 in a shape = any size) |
| `g.declare_model(id=, title=, kind=, files=[...], huggingface={...}, ...)` | `[[tool.graft.models]]` (`graft.model_decl` keys) |
| `g.declare_card(id=, title=, maker=, section=, summary=, versions=[...], tags=, extras=, template=, pick=)` (since 0.1.5) | `[[tool.graft.cards]]` (`graft.card_decl` keys): the model library's card for declared models |
| `g.category_label(path, label)` | `[tool.graft.category_labels]` |

`modules` entries may be globs over the plugin's `src` (`*` one name part, `**` any number):
`modules = ["graft_core.**.nodes"]` imports every `nodes` module, so a new folder needs no pyproject edit.

## 1b. The core pack's toolkit (`graft_core.toolkit`)

What a plugin may use of the core pack. It names `graft.core` under `requires` and imports the module it needs:

| Module | For |
|---|---|
| `weights` | model files: what they hold, reading them, filling a module built without memory |
| `descriptors` | the descriptor a loader node returns in its handle |
| `attention` | one attention call that picks the fastest kernel the machine has |
| `images` | images and masks as tensors, pictures and file bytes |
| `saving` | where a node saves its files, and what it writes into them |
| `audio` | levels, lengths, channels, rates and spectra of audio tensors |
| `family` | registering a model family and its VAE, so the shared nodes serve it |
| `text` | text encoders, image encoders and language models |
| `lora` | which module each name of a LoRA file means, and running a patched model |
| `sampling` | what a network adapter and a sampler extension are written with; a sampler of the plugin's own in the Sampler's list (`register_sampler`, provisional, since 0.1.1) |
| `video` | reading a video of any length piece by piece (`open_video`, provisional, since 0.1.1), frame guides, a latent made from another (`with_samples`: sound, frame rate and masks stay), tiled and chunked VAE runs, the ffmpeg program |
| `references` | reference images and videos a conditioning carries |
| `onnx` | ONNX graphs as models of the model manager |

- Each module lists its promised names in `__all__` and its provisional ones in `PROVISIONAL`; [the plugin guide](../plugins.md#what-a-plugin-may-import) has both
  by module. In `PROVISIONAL`, `FamilySpec.lora` means that field of the class.
- A plugin that uses only promised names loads and runs in every 0.1.x release: names and optional arguments are
  added, none is taken away or changed. A provisional name may change, and the changelog says so. Everything else of `graft_core` may change without a word.
- `graft_core.packs` is for the packs that ship with Graft (plugins named `graft.*`); `python -m graft check` refuses it in others.
- A name that gets a better one stays in all of 0.1.x: it logs the new one once per plugin (`graft.deprecated(old, new)`).
- `python tools/public_api.py` prints every public name of both with its signature and marks the provisional ones; `--check` says what lacks a docstring or a type, and which
  promised name takes or returns something provisional.

Besides the declarations, values and the context, `graft` has: `module_device`, `is_streamed` (placed models), `ram_info()` (`RamInfo(total, free)`),
`latent_rgb(latent)` (a small picture of a latent, as the previews show it) and `is_out_of_memory(error)` (whether an error means
that memory ran out, whatever raised it). Provisional, beside `g.comfy`, `ctx.audio_chunk` and `ctx.stream`: `hold_cache(key, label, size, release)` (a cache of the plugin that the
worker may empty when memory is short; the key starts with the plugin's name), `lookup_loader(name)` (the function behind a loader's name) and `model_folders()` (every folder the
app searches for models, for a small file a node finds by its name; ask in every run).

**Functions a plugin hands over** (a model loader, `FamilySpec.adapter`, a VAE's `encode`, a guide mapper) are called with the arguments of 0.1.0. One that a
later 0.1.x adds goes by keyword, and only to a function that names it or takes `**kwargs` (`graft_core.callbacks.named` in the core pack). So name the
arguments you use, and do not take `**kwargs` only to pass it on.

## 2. Value classes (`graft.values`)

| Class | Fields |
|---|---|
| `ImageValue` | `tensor` `[B,H,W,3]` float32, RGB, sRGB-encoded, 0..1, any device |
| `MaskValue` | `tensor` `[B,H,W]` float32 0..1 |
| `LatentValue` | `samples` N-D in model space (VAE scale/shift applied: `[B,C,h,w]` image, `[B,C,T,h,w]` video, `[B,C,L]` audio), `arch`, `noise_mask` `[B,1,h,w]`?, `batch_index`?, `parts` {name: tensor}? (joint audio + video), `part_masks` {name: mask}? (per-part noise masks of a joint latent), `fps`?, `sample_rate`? |
| `AudioValue` | `waveform` `[B,C,S]` float32 -1..1, `sample_rate`, `labels`? (stem names) |
| `VideoValue` | `frames` `[F,H,W,C]` float32 0..1 or None, `fps`, `audio: AudioValue`?, `source: VideoSource(path, start, end)`? (frames read on demand), `fps_num`/`fps_den`? |
| `ConditioningValue` | `arch`, `entries: [CondEntry(cross_attn [B,T,D], pooled [B,P]?, extras: time_ids / guidance / mask / area / strength)]`; regional fields `mask`, `area`, `area_unit`, `mask_strength`, `set_cond_area` are properties stored in `extras` (`REGIONAL`, `REGIONAL_MASK`) |
| `ModelHandle` | `descriptor`, `key`, `arch` — models, CLIPs, VAEs, upscalers; derive new descriptors, never mutate |
| `ModelFileRef` | `path`, `sha256`, `name`, `kind`, `arch` |
| `ModelDirRef` | `path` (the folder), `sha256` (content hash over its files), `name`, `kind`, `arch`; `file(*parts)`, `config(name="config.json")`, `shards(pattern="*.safetensors")` |
| `FileValue` | `path`, `mime`, `meta` |

Latent conventions are stored with the arch: SDXL VAE scale 0.13025; FLUX AE scale 0.3611, shift
0.1159, 16 channels. SDXL VAE decodes in bf16 where supported, else fp32 (fp16 overflows).

## 3. Context (`graft.context.Context`, implemented by `graft_worker`)

`task_id`, `node_path`, `device`, `memory_mode` (`auto | gpu | model_offload | sequential_offload`),
`oom_retry` (the host's one retry after an out-of-memory failure), `effect` (`graft.EffectInfo(approved, idempotency_key)`
for a side-effect node, else `None`: do the effect only when approved, and at most once per key), `log` (forwarded as
`log` frames), `models: ModelManager`, and:

| Method | Contract |
|---|---|
| `progress(step, total, activity="sample", message=None)` | throttled to ≥ 30 ms |
| `preview(value, arch=None)` | throttled to `min_interval_ms`; latent → RGB via the arch's matrix |
| `check_cancelled()` / `cancelled` | raises `g.Cancelled`; call per step, per tile, between load shards |
| `step_callback(total, arch=...)` | returns `cb(step, x0=None)`, called after finishing step `step` (0-based): reports progress `step + 1` of `total`, a throttled preview of `x0` when given, then checks for cancel |
| `generator(seed)` / `noise(seed, shape, start_index=0)` | CPU generator; one generator per batch, `start_index` replays item `i` alone ([worker-protocol.md §9](worker-protocol.md)) |
| `stream(port, part)` | a piece of output `port` shows on the node while it still runs; the full value still comes with the result, and only that is cached. `str`: adds to what came before, in whole characters. `AudioValue`: follows what came before. `ImageValue`: finished pictures, the newest shows (provisional, since 0.1.1) |
| `audio_chunk(port, pcm, rate)` | the older form of `stream` for sound, from a tensor (provisional) |
| `temp_path(suffix)`, `emit_file(path, mime, meta=None)` | a file for the length of the task; hand a file to Graft |
| `sink()` | a `g.Sink` for an output node, else None: `output_dir`, `filename_prefix`, `manifest_json`, `graph_json`, `model_roots` |
| `outputs_dir`, `cache_dir` | Graft's outputs folder; a folder of the plugin's own for what it can make again (`<data>/worker/cache/plugins/<plugin>`). Until alpha.7 all plugins shared one folder: a plugin finds a copy of what was there |
| `resolve_model(ref)` | host-resolved path |

## 4. Model manager (`ctx.models`)

`get(key, load=…, bytes_hint, label, arch, offload, residency)`, `materialize(handle)`, `use(*entries, device, workspace)`,
`fits(workspace, *entries)`, `offload(key, tier)`, `unload(key)`, `trim(target_free)`, `host_copies(module)`.
This is `graft.ModelManager`, what a plugin may use; `graft_worker.models.ModelManager` implements it and has more, for the worker alone.

- **Entries and tiers.** `get` returns the entry for `key`, calling `load()` (without any lock held) when it is not
  resident; `load` is kept as the entry's loader. Tiers: `gpu` (on the accelerator), `cpu` (in RAM), `mmap` (the RAM
  copy dropped, `module` is None; the loader rebuilds it from the memory-mapped weight file, so a node's `load` should
  map its weights: safetensors `safe_open`, `torch.load(…, mmap=True)`). `get` and `use` rebuild an `mmap` entry on demand.
  Every move is logged on `graft.models` with its reason and sent to the host as `model_state`.
- **LRU and pinning.** Eviction takes the least recently used *unpinned* entry. `use(*entries, device=None)` pins for
  the call, makes room (offloading LRU unpinned accelerator entries to the CPU), places the entries per the memory
  mode, and unpins on exit; a pinned entry is never moved, whatever the pressure. `device=torch.device("cpu")` runs the
  entries on the CPU (encoders on the CPU) and keeps them off the accelerator.
- **Budgets.** `WorkerSettings.ram_budget_bytes` caps the `cpu` tier plus the pinned host memory streaming holds:
  when loads or reloads exceed it, LRU unpinned entries that have a loader drop to `mmap` (kept-loaded ones never; if
  everything left is pinned a warning is logged and the budget is exceeded rather than failing the task).
  `ram_keep_free_bytes` does the same while the system has less RAM available than that; it stops when a move gives
  nothing back (weights that are still views of their file cost no RAM of their own).
  `vram_budget_bytes` emulates a smaller card: free accelerator memory is the budget minus what torch has allocated
  (also bounded by the real free memory), and torch's allocator is capped at the budget, so an allocation past it fails
  as it would on that card.
- **Workspace.** `use(…, workspace=bytes)` is the call's activation estimate (a VAE decode computes one from the
  latent size). Before the call, models not in it leave the accelerator until its incoming models plus the workspace
  are free (kept-loaded ones last). In `auto` without an estimate the call still gets the auto headroom (a quarter of
  the card, at least the reserve) by moving idle non-kept models off, so a large decode after a sampler does not run
  out of memory with the sampler's model resident. `fits(workspace, *entries)` says whether the entries plus the
  workspace fit once every model not in use has moved off; a node switches to a tiled path when it does not.
- **Pinned host memory.** Streaming pins a fixed ring of 2–3 slots of the largest block, and whole-module moves a ring
  of four 32 MB chunks, both page-locked with `cudaHostRegister` at their exact size. The process-wide pinned total is
  capped: 90 % of RAM minus what disk swap (zram excluded) does not cover of 16 GiB, 45 % of RAM on Windows; past it the
  buffers stay pageable. Taking hooks off, unloading, dropping to `mmap` and the end of every task hand torch's cached
  pinned blocks back (`torch._C._host_emptyCache`); `model_state` reports `pinned_host_bytes`.
- **File-backed weights.** Loaders assign memory-mapped file tensors (safetensors `safe_open`, GGUF mapped
  copy-on-write), so a model in the `cpu` tier costs page cache, not anonymous RAM. Moving a module to the accelerator
  reads those tensors' byte ranges from the file with a thread pool into the pinned chunks (copies overlapped with the
  reads); moving it back frees the device copy and binds the file tensors again when the device copy is unchanged (a
  device-side digest) and the file tensors are too: on Linux their pages are still the file's, elsewhere their digest is that
  of the copy. Without `/proc` (Windows, macOS) a file is known by how it was opened: what torch maps privately, as
  `safe_open`, `load_file` and `torch.load(…, mmap=True)` do, counts; a GGUF's own mapping does not and is copied back.
  A file that was written since it was opened is not trusted. A weight changed on the device (a LoRA merged in place, any
  other patch) or a tensor that is not file-backed is copied back, so patches survive offloading.
- **Memory modes** (`ctx.memory_mode`, `auto | gpu | model_offload | sequential_offload`): `gpu` keeps models on the
  accelerator after the call (offloaded only to make room), `model_offload` moves the whole module there for the call
  and back to the CPU after it, `sequential_offload` leaves the module on the CPU and runs it through group-offload
  through `models/offload.BlockStreamer` (weight streaming with partial residency, below; replace
  `ModelManager.group_offload_hook` to use another). `auto` takes `gpu` when the call's models plus its workspace fit
  in the accelerator's free memory (what other programs hold is not free) plus what this worker's idle models hold,
  minus the reserve (a tenth of the card, at least 512 MiB), never more than the card minus the reserve minus models in use elsewhere, else
  `sequential_offload` (`model_offload` would hold the same bytes during the call, and models joined in one call
  cannot be placed by it); explicit `model_offload` also goes sequential for joined models that do not fit together.
  `ExecHints.oom_retry` (the host's one retry after `out_of_memory`) runs the call in `sequential_offload`, planned from the failure
  (`models/learned`): 1.25 times what the call had taken beside its models, with the piece it did not get, stays free, and a model holds at most half
  of what it held. If that runs out too, and not every block was streamed yet, the worker runs the node a last time with every block streamed. The plan is kept
  for calls of the same node, models and sizes until the worker ends, and used while the whole models do not fit beside that need. `get(…, offload="whole" | "sequential" | "none")` overrides the mode
  for one entry (`none`: the manager only pins and reloads it; the node places it). Without an accelerator
  (the CPU-only worker) models stay in the `cpu` tier and only `mmap` moves happen.
- **Weight streaming** (`BlockStreamer`). Blocks are the children of the module's large `ModuleList` / `Sequential`
  stacks (several, in registration order), else its direct children. The rest of the module, tensors under 64 KB and
  tensors shared between blocks stay on the accelerator. On every use the entry gets the accelerator memory free now
  (other programs' share respected) plus what it holds, minus the call's workspace (the auto headroom without one) and
  the reserve, capped by its budget; idle models leave first while that is less than the whole model. In it the plan
  keeps the rest, `depth + 1` device slots of the largest block (the block running and the next two copied in) plus the
  largest dequant/cast output of one layer, and as many whole blocks resident as fit, spread over the model in
  bit-reversed order. A streamed block's packed bytes (quantised formats stay packed: they are decoded in the layer's
  forward) go file or CPU tensor → pinned host slot → one H2D copy on a copy stream → device slot; the block's forward
  pre-hook waits for the copy's event on the compute stream, binds the slot's views, then runs the streamer's
  `on_upload(index, block)` callbacks (per-block patches) before the forward; its forward hook binds the CPU tensors
  back and records the event that frees the slot. Host slots are refilled only after their last copy's event, device
  slots overwritten only after the compute stream's event, and nothing is allocated on the copy stream. The streamed
  entry stays in the `cpu` tier; what it holds on the accelerator counts as accelerator memory. It stays there between
  calls: the next one uploads only what its plan changed, and the plan grows only by two blocks or more. When another
  model or call needs room, idle whole models leave first; then a streamed one gives back what is missing, in whole
  blocks, and the hooks come off only if that is not enough. A model of the call itself never leaves for its own call. A descriptor's `budget_gb` (decimal GB) caps what its entry may
  hold on the accelerator, and an entry larger than its budget always streams (`ModelManager.set_budget` sets it in
  code). What was written into resident blocks is kept when they
  leave the accelerator (copied to the CPU), unless the patch has a record of it: Graft's own LoRAs give such a tensor its
  original back, so it is the file's again, and are applied once more to the blocks that come back. With nothing free the plan
  is for 0 bytes: no block is resident, and the rest and one slot still go on the accelerator. If they do not fit, the
  module gets its CPU tensors back and `use` raises `ModelOutOfMemory` with the model's name.
- **Text encoders.** A descriptor with a `device` (`auto | gpu | stream | cpu`) is a text encoder: `cpu` runs it on the
  CPU (`loading.memory.encoder_device`), `stream` always streams it, `gpu` and `auto` place it like any model (whole
  when it fits the memory free now, else streamed; a large encoder no longer falls back to the CPU).
  `free_after_encode` (`auto | true | false`): `true` drops it to `mmap` after each use; `auto` does when it is over
  8 GB and a model over 12 GB is known, and before a model over 12 GB is loaded or placed.
- **OOM capture.** A `MemoryError` / torch `OutOfMemoryError` leaving `use()` gets a note with the mode, level,
  accelerator memory and every entry's tier, size and pin state (it reaches the host in `ErrorInfo.detail`); then
  every unpinned entry leaves the accelerator and the cache is emptied so the retry starts clean. A model that
  cannot fit at all raises `ModelOutOfMemory` (a `MemoryError`, so `out_of_memory`). While other programs hold a quarter of
  the card or more, the message says how much they use and the hint is to close them.
- **Descriptors and loaders.** `@g.model_loader("myplugin.checkpoint")` registers `fn(descriptor: dict) -> module`
  (`graft.loaders`). A model descriptor carries `loader`, `key`, `arch` and optionally `name` and `bytes`;
  `materialize(handle)` rebuilds an entry that is not resident through it. After a worker restart the host's old
  `resident` handle (it names the dead worker and carries the descriptor) is turned into a `ModelHandle` the same way,
  so descriptor-backed models survive restarts; `model_cmd prefetch` loads a descriptor's model into the `cpu` tier
  (or `mmap`) on a helper thread while a task runs.
- **Free VRAM** (the host's command, not for plugins). `free_vram(mode, target_free)`: `offload` (accelerator models to the `cpu` tier), `unload` (models
  leave the worker), `trim` (least recently used accelerator models to the `cpu` tier until `target_free` bytes are
  free); models in use or kept loaded stay; then both caches are emptied.
- Residency changes and `model_cmd` replies are reported as `model_state` (entries with tier, pinned, last use,
  residency; VRAM `{total, free, reserved}` where `total` and `free` honour the budget; RAM; pinned host bytes).

## 5. Entry points

| Command | Purpose |
|---|---|
| `python -I -X utf8 -m graft_worker` | the worker process (the host launches it) |
| `python -m graft build-manifest <plugin dir> [--out FILE]` | write `graft-plugin.json` (atomic; same declarations, same bytes) |
| `python -m graft check <plugin dir>` | import + consistency, no GPU: stale manifest, duplicate node ids or ports, entry that does not resolve or does not accept every input, `resources.models` / `caps_from` naming a missing input, opaque classes not listed in `[tool.graft].opaque_types` (declared but not yet registered is a warning), architecture ids (port types, bounds, model rules, model filters) that neither the plugin nor graft.core declares (detection sub-types such as `clip_l` and `t5xxl` are accepted as a model filter; a warning when graft.core is not installed or the plugin `requires` others), a port type with a type variable that `type_params` does not list, a former name (`was`, `choices_were`) that is a current name or claimed twice, a name the plugin declares or registers (an architecture, model kind, loader, opaque kind, cache, family, VAE, text recipe, sampler hook or extension and the like: plugin-manifest.md, "Names") without the plugin's name or package name in front (unless in `[tool.graft].unprefixed`), a plugin name that starts with `graft.`, an import of `graft_worker`, of `graft_core` outside `graft_core.toolkit` or of a toolkit module's own imports, and anything the plugin raises while it is imported (one line: file, line, reason); a GPU node's model input that `models=` does not name, and a category or a category label outside the shared tree (plugin-manifest.md 3.1), are warnings, as are the provisional names the plugin uses (one line, with their places), a dependency with one exact version or no range and an import of the toolkit without `requires` for `graft.core`. Exit 1 on problems |
| `python -m graft_worker.run_node <plugin dir> <node id> --inputs inputs.json --out <dir>` | run one node, or `--chain chain.json` (steps whose inputs may be `{"$from": "<step>.<port>"}`, kept resident in the worker), outside the app. The fake host starts the real worker as a child process, speaks the protocol, prints a transcript, writes previews as PNG, results as JSON and output-node files under `<out>/files`. Options: `--cancel-after`, `--cancel-grace`, `--ping-every`, `--preview-ms`, `--repeat`, `--manifest-hash`, `--with <plugin dir>` (another plugin loaded before it in the same worker, for a chain through nodes of both; repeat it), `--pythonpath` (the worker reads `PYTHONPATH` instead of running isolated with `-I`, so `graft_worker` and the packs of a checkout need not be installed). Needs the plugin's built `graft-plugin.json` |

## 5a. Diagnostic plugin (`graft.diag`)

`python/graft-worker/plugins/graft-diag` is an ordinary plugin (own manifest and lock) whose nodes exist to
exercise the runtime on the CPU: `Echo`, `Sleep` (progress, cancel between slices), `PrintSpam` (Python and C
prints), `Crash` (exception, user error, dependency, out of memory, exit, abort, segfault, SIGKILL), `Hang`
(ignores cancel), `ProgressPreview` (progress and throttled previews, returns an image), `NoiseHash`
(SHA-256 of `ctx.noise`, per item), `FakeModelLoad` / `FakeModelUse` / `FakeModelPressure` (model manager entries with
a registered loader, resident model values, loads while another model is pinned), `TensorSource` / `TensorDigest`
(a seeded float image with the SHA-256 of its bytes, and the digest of an imported image: the transfer evidence),
`SavePng` (output node writing through the sink), `EffectWrite` (a side-effect node: reads `ctx.effect`, refuses without
approval, writes one file per idempotency key and reports `performed = false` on a repeat), and `FakeMemoryModelLoad`
(with a `memory_mode` input carried in the model descriptor) / `FakeMemoryModelUse` (raises a simulated out of memory
when the model's share on a `card_mb` card does not fit in that mode; `auto` tries `gpu`, then `model_offload` on the
host's `oom_retry`). Only `NoiseHash` needs torch.
`GRAFT_DIAG_IMPORT_DELAY_S=<s>` makes importing the plugin sleep silently first (a first import under an
antivirus scan), to exercise the supervisor's start-up progress.

## 6. Environments (uv)

The app locates uv (`GRAFT_UV` → bundled next to the executable → `uv` on PATH in development → a
copy it fetched earlier into `<data>/bin`; when none is found it downloads the pinned uv release itself),
installs uv-managed Python 3.13 into `<data>/py` (`UV_PYTHON_PREFERENCE=only-managed`; system Python is
never used), and builds one environment per compatible plugin group under the short path
`<data>/e/<8 hex>/` with `UV_CACHE_DIR=<data>/uvc` (MAX_PATH). The generated environment project's
dependencies are the union of the group's locked pins plus the SDK and worker, with the PyTorch CUDA
index as an explicit uv index for `torch*`; `uv lock` then `uv sync --frozen`. Plugins load by path, so
editing plugin code never touches the environment. Updates stop the environment's worker first
(Windows file locks), run under an environment lock file, and are approval-gated when they download.
Development: each project here is a uv project with its own `uv.lock`
(`uv lock --project python/plugins/graft-core-nodes`).

Implemented in `crates/graft-workers/src/env` (`EnvManager`):

- **Planning** (`plan`): a plugin's pins are the registry packages of its `uv.lock` reachable from its runtime
  dependencies (its own optional extras are not followed). `graft.*` plugins are placed first, then those that require
  a Python plugin or are required by one, then the rest; each after the ones it requires, else by name.
  - A plugin that requires Python plugins, directly or through plugins without a Python side, joins their environment
    with its group and Python (environments of several are joined). Its pins fill only names nobody pinned. It is turned
    off (`EnvManager::turned_off`, `NodeRegistry::disabled`) when its `[project].dependencies` or `requires-python`
    exclude a version that is there, or name a source of its own for a package that is pinned; a pin of another plugin
    outside Graft gives way when the plugin's own pin suits everyone.
  - Any other plugin is grouped by (worker kind, `group`, Python version). One whose pins clash with the environment it
    would join (same package, other version, overlapping markers) gets an environment of its own and a note naming the
    clash.

  The environment id is 8 hex of blake3 over kind, group, Python version and plugin names.
- **Generated project** (`<data>/e/<id>/pyproject.toml`, virtual): dependencies = `graft-sdk`, `graft-worker`
  (editable path sources from the bundled or source `python/` folder) + each plugin's `[project].dependencies`;
  `constraint-dependencies` = the pins of the plan (runtime pins from `graft-worker`'s lock fill only names no
  plugin pinned); plugin path sources made absolute; any index on download.pytorch.org becomes one explicit
  `pytorch` index for the chosen wheel set; other named indexes are carried over. Built from the same inputs,
  the core pack's environment locks exactly the core pack's versions.
- **Wheel set**: `GRAFT_TORCH_INDEX` if set, else the first entry of the plugins' `torch.indexes` that the
  installed NVIDIA driver and the card support (`cu130` ≥ 580, `cu128` ≥ 570, `cu126` ≥ 560; cards before Turing only
  `cu126`, RTX 50 cards only `cu128` and newer), else `cpu`. With another wheel set than the one of the locks, torch and
  torchvision keep the locks' release (or the last one of a set PyTorch no longer builds, always as the pair that belongs
  together), the pins of what only they ask for in the lock's dependency graph are let go, and uv starts from the locked versions.
  When that has no solution, one more try takes every locked version as a preference, and the log says so.
- **Build** (`ensure`): under `<data>/e/<id>.lock` (and `<data>/py.lock` for the Python install): `uv python
  install --no-bin --no-registry <ver>` (no shims on PATH, no Windows registry entry), `uv lock`, `uv sync
  --frozen`; uv runs with `UV_CACHE_DIR`, `UV_PYTHON_INSTALL_DIR=<data>/py`, `UV_PYTHON_PREFERENCE=only-managed`,
  `UV_NO_CONFIG=1`, and `UV_OFFLINE=1` unless the user approved this environment's build (`allow_downloads(env)`,
  used up by the next `ensure`) or a setup runs: a build that
  needs the network fails with `DownloadRequired` (the approval prompt), never fetches silently. `graft-env.json`
  records the hash of the generated project, the lock hash (blake3, `EnvInfo.lock_hash`) and the wheel set; an
  environment built from the same inputs is reused without running uv. `plan` regenerates the project for the
  recorded wheel set and compares hashes: equal → `Ready` (with the recorded lock hash), different (a plugin's
  lock, dependencies or sources changed) → `Outdated` (no lock hash); `ensure` and `WorkerPool::ensure` rebuild an
  outdated environment before a worker uses it, and `ensure` also re-checks the wheel set against the driver. A
  failed build of an environment that was built before leaves it `Failed`; one that was never built stays
  `Missing` ("not set up") and the build's error goes to the caller. Phases and uv output stream as
  `EnvEvent`s. Before `uv sync` the record loses its hash, so a build that stops half-way leaves `Outdated`, never
  `Ready`. On a resolver failure (`refit`) uv locks the `graft.*` plugins alone, then with one more plugin each time. A
  plugin that does not go with those before it first loses its pins and, when its ranges do not go either, is turned off (or
  gets its own environment when it requires nothing there). `<data>/e/fits.json` keeps the answer until the plugin or the
  versions before it change. The environments are then planned anew: the build goes on, or ends with `Replanned` when
  its environment is gone. With nobody to blame the failure is `Conflict`; offline, proxy, timeout, disk-full, certificate and checksum
  failures are `EnvError::Setup(SetupFailure)` (kind, title, what to do, uv's error lines). A uv step that fails
  on the network is run again up to four times (5, 15, 30 s apart); uv keeps finished wheels in its cache, so a
  retry continues where the connection dropped.
- **uv download** (`uv_pin.rs`: the pins, the only place the version and checksums live, with how to bump them,
  and the fetch): when no uv is found and downloads are allowed, the pinned release archive for this platform
  (Linux and Windows x86_64 and aarch64, macOS) is fetched into `<data>/bin/.download/` by the same downloader
  as declared models (graft-registry `download::fetch`: HTTP range requests, so a dropped connection or a killed
  process resumes from the bytes on disk; 20 s connect and 45 s stall timeouts; six attempts), its size and
  sha256 checked against the compiled-in values (a mismatch is deleted and fetched once more), and only
  the `uv` executable unpacked into `<data>/bin` with `uv.version` beside it. Proxies come from
  `HTTPS_PROXY` / `ALL_PROXY` / `HTTP_PROXY` (as uv reads them); `GRAFT_UV_DOWNLOAD_URL` names a mirror. An
  explicit `GRAFT_UV` that does not exist is an error, never replaced by a download.
- **Setup** (`setup.rs`, `sizes.rs`, `progress.rs`): `setup_plan(probe)` lists the steps (uv when needed, the
  managed Python, PyTorch with its CUDA libraries for the chosen wheel set, the other plugin dependencies, the
  install) with download sizes read from the plugins' locks (the wheel uv would pick for this platform; wheels
  the PyTorch index lists without a size are measured with one HEAD request each when `probe`, else estimated),
  minus what the environment or uv's cache already holds, and the disk check (about twice the download for uv's
  unpacked cache plus twice each environment's share, plus 2 GiB, against the free space of `<data>`).
  `setup(only)` refuses to start without the space, fetches uv, then builds each environment that is not ready
  with downloads allowed for its duration. `SetupProgress` (`subscribe_progress`) reports each step's state,
  bytes and current activity, read from uv's `Downloading` / `Downloaded` / `Prepared` / `Installed` lines
  against the sizes in the environment's own lock. The app's setup screen (shown at first start when an
  environment is missing, and when a run needs one; Window > Python Setup, Ctrl+Shift+P) and `graft env plan` /
  `graft env sync` (text progress; `-v` adds uv's lines) drive these. The run approval `sync_environment` in
  the app is answered by that screen (Set up; Later leaves the run waiting until the setup is started), not by
  the generic approval dialog.
- **Locations**: `GRAFT_UV` → `uv` next to the executable → PATH → `<data>/bin`; `GRAFT_PYTHON_ROOT` overrides where
  `graft-sdk` / `graft-worker` and the built-in packs (`plugins`) come from (the lookup without it: core-api.md §Start); `GRAFT_UV_CACHE_DIR` overrides `<data>/uvc` (development: reuse
  an existing uv cache instead of downloading wheels again).
- Updating an environment stops its worker first: `WorkerPool::sync_env`.

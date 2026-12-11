<!-- proposal-risk, part 2 of 3; continued from part-1.md -->

## 5. Execution and scheduling (`leaxer-engine`)

### 5.1 Compile pipeline

```text
Document ──resolve──► typed graph ──check──► pruned DAG ──fold──► keyed plan ──► Job
   (migrations,        (unify, arch,        (only nodes that      (Rust pure nodes with   (seeds resolved,
    catalog lookup,     capabilities,        reach a saver,        constant inputs are     keys computed,
    subgraph inlining   auto-map marks)      preview or declared   evaluated now)          placement chosen)
    as call sites)                           interface output)
```

```rust
pub struct Plan {
    pub tasks: Vec<Task>,                 // static part, topologically sorted
    pub regions: Vec<DynamicRegion>,      // map / loop / retry / auto-map bodies, instantiated at run time
    pub outputs: Vec<(NodePath, PortName)>,
    pub seeds: BTreeMap<NodePath, u64>,
}
pub struct Task {
    pub id: TaskId, pub node: NodePath, pub ty: NodeTypeRef,
    pub inputs: BTreeMap<PortName, InputSource>,   // Const(Value) | From(TaskId, PortName) | RegionArg(..)
    pub keys: BTreeMap<PortName, CacheKey>,
    pub placement: Placement,                      // Rust | Worker(EnvId)
    pub resources: ResourceDecl,                   // models used (by input port), VRAM estimate from manifest formula
    pub lazy: BTreeSet<PortName>,                  // If/Switch branches
    pub side_effect: bool,
}
```

- **Demand-driven evaluation.** Execution starts from requested outputs and pulls inputs; `lazy` inputs (If,
  Switch) are only evaluated once the selector is known, so untaken branches never start a worker.
- **Constant folding** runs Rust pure nodes (math, compare, string template, wildcard with a fixed seed, list ops)
  at compile time. A graph of primitives never starts Python.
- **Seeds** are resolved here: `Fixed` as is, `Random` from the OS RNG, `Increment` from `runtime.seed_counters`
  (advanced after queueing). Resolved seeds are in the keys and in the manifest.
- **Placement:** Python nodes go to the worker of their plugin's environment. All built-in GPU nodes share one
  environment, so loader → encode → sample → decode chains are co-located by construction; across
  environments the plan inserts explicit `Transfer` tasks (export to shm → import), which are rare and visible
  in the queue panel.

### 5.2 Control flow

| Construct | Semantics | Keys |
|---|---|---|
| `If(cond: Bool, then: T lazy, else: T lazy) -> T` | evaluates one branch | key of chosen branch output |
| `Switch(index: Int, in_0..in_n: T lazy) -> T` | evaluates one input | same |
| `Map(list: List<T>, body: Subgraph(T) -> U) -> List<U>` | instantiates the body per element; elements run in model-affinity order | per element content key |
| auto-map | implicit Map of a single node when fed `List<T>` for `T` | same |
| `Loop(init: S, count: Int, body: Subgraph(S, Int) -> S) -> S` | sequential fold; also used to apply detailer passes over a list (index into a list inside the body) | chain of keys |
| `Retry(seed: Seed, max: Int, body: Subgraph(Seed) -> (T, accept: Bool)) -> (T, attempts: Int, accepted: Bool)` | attempt *k* runs the body with seed `seed + k`; stops at the first `accept = true` or after `max` attempts, returning the last result with `accepted = false` | per attempt; earlier attempts are cache hits on re-run |

Bodies are subgraphs (functions with typed interfaces) stored in `subgraphs`; a body instantiation is a
`DynamicRegion` expanded into tasks by the scheduler when its inputs are ready.

### 5.3 Scheduler

One job runs at a time per GPU device; Rust tasks of the running job run concurrently on a blocking pool; queued
jobs wait (priority, then FIFO). Inside a job:

1. Ready set = tasks whose inputs are available (or cache-hit).
2. **Cache probe** first: memory hit → reuse handle; disk hit → `Import`; miss → schedule.
3. **Model-affinity choice:** among ready GPU tasks prefer the one whose `resources.models` are already resident
   on the GPU per the latest `Residency` report; ties broken by the topological order of the original graph,
   preferring to finish a branch (frees intermediates). This makes a mapped "FLUX base → SDXL detail" graph run
   all FLUX base passes, then swap once, then all SDXL passes — instead of swapping per element.
4. **Pre-swap hint:** when the next task needs a model that does not fit beside the resident set (VRAM estimate
   from the manifest formula + model sizes), send `Unload { tier: Cpu }` for the least-recently-used unpinned
   resources not needed by any ready task.
5. **Value lifetime:** the engine reference-counts handles by remaining consumers in the job plus the cache LRU;
   when both drop to zero it sends `Release`.

### 5.4 Progress, previews, cancel

- `Progress` and `Preview` frames are forwarded as `JobEvent`s. The engine keeps only the latest preview per node
  (latest-wins mailbox), so a slow consumer never builds a backlog.
- **Cancel** is cooperative then forceful: `Cancel { task }` → the SDK sets a flag checked by `ctx.check()` (every
  sampler step, every tile, every model-load stage) → `Failed { kind: Cancelled }`. If no acknowledgement arrives
  within the token-defined cancel deadline (default 5 s; model loads can block in C code), the supervisor kills
  the worker, the job is reported "cancelled (worker restarted)", and the worker restarts lazily.

### 5.5 Worker supervision (`leaxer-engine::worker`)

```text
         spawn            Ready             Execute                Result/Failed
Absent ────────► Starting ───────► Idle ───────────► Busy ───────────────────► Idle
   ▲                │ timeout/exit   │ idle timer        │ exit / EOF / no heartbeat
   │                ▼                ▼                   ▼
   └──────────── Dead ◄──── Draining (Shutdown{grace}) ◄─┘  → in-flight tasks fail cleanly
```

- **Spawn** on demand: `<env>/python -I -m leaxer_sdk.worker` with a scrubbed environment (no `PYTHONPATH`,
  `PYTHONNOUSERSITE=1`, `ULTRALYTICS_SAFE_LOAD=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `DIFFUSERS_OFFLINE=1`), stdin/stdout piped for the protocol, stderr piped into the log console.
- **Ready timeout** generous on first start of an environment (torch import plus antivirus scanning on Windows),
  short afterwards; both are tokens in the engine config, not literals.
- **Heartbeats** come from a Python thread every 2 s while busy (GIL is released inside CUDA work); 60 s of
  silence while busy is treated as a hang → kill → tasks fail with the last stderr lines attached.
- **Crash:** pipe EOF or non-zero exit → in-flight tasks `Failed { Internal, "worker exited with …" }` with the
  stderr tail; handles of that worker are invalidated in the engine (cache index entries that were memory-only
  are dropped; disk entries survive); the next demand respawns. Three crashes within a minute mark the
  environment unhealthy until the user retries from the queue panel.
- **Idle shutdown:** after the idle timeout (default 10 min, configurable, 0 = never) a `Shutdown` frees all
  VRAM. Kill-to-unload is also the fallback for code that does not release memory.
- **Lifetime coupling:** the worker exits when its stdin closes (covers a crashed app on every OS). On Windows the
  worker is also assigned to a Job Object with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`; on Linux the child sets
  `PR_SET_PDEATHSIG`.

### 5.6 Noise and determinism

Initial noise: `torch.Generator("cpu").manual_seed(seed)`, `torch.randn(shape, dtype=float32, device="cpu")` for the
whole batch, then moved and cast — the same recipe as ComfyUI, so deterministic samplers can be compared
numerically. Per-step noise for ancestral samplers comes from a CPU generator seeded by `seed` and advanced per
step; SDE samplers use a Brownian tree on CPU seeded by `seed`. Rust-side randomness (wildcards, random choice,
random seeds) uses a small documented PRNG (SplitMix64 → PCG32) implemented in Leaxer, so streams never change
when a dependency is upgraded.

## 6. Python worker, SDK and environments

### 6.1 Environments (`leaxer-plugins::env`)

- Each plugin ships `pyproject.toml` + `uv.lock`. Torch comes from an explicit PyTorch index declared in
  `[tool.uv.sources]` with mutually exclusive extras per accelerator (`cu130`, `cu128`, `cpu`) declared as
  `[tool.uv] conflicts`; the app picks the extra from the detected driver (`nvidia-smi --query-gpu=driver_version`,
  falling back to `cpu`).
- **Environment identity** = hash(sorted plugin ids@versions + lock hashes + extra + Python version). Plugins whose
  locks are mutually compatible share one environment (the built-in packs always do); one worker per environment.
- Creation: `uv python install 3.13 --managed-python` into `<data>/py`, then
  `uv venv <data>/e/<id8> --managed-python --python 3.13` and `uv sync --frozen --extra <acc>` with
  `UV_CACHE_DIR=<data>/uvc` and `UV_LINK_MODE=hardlink` (falls back to copy across volumes). The bundled uv
  binary is used in the product; development uses the installed uv. Python is never taken from the system.
- **Updates** stop every worker of that environment first (Windows file locks), then build the new environment
  beside the old one and switch atomically.
- Short paths everywhere (`e/<8 chars>`) to stay below MAX_PATH with torch's deep package tree.

### 6.2 Worker process (`leaxer_sdk.worker`)

1. **Claim the protocol channel:** `proto_out = os.fdopen(os.dup(1), "wb", buffering=0)`,
   `proto_in = os.fdopen(os.dup(0), "rb", buffering=0)`; then `os.dup2(2, 1)` and `sys.stdout = sys.stderr`,
   and point fd 0 at the null device. From here every `print` (Python or C) goes to stderr, which the
   supervisor shows in the log console (R11).
2. Configure logging → `Log` frames (level-filtered); tqdm disabled via env; warnings captured.
3. A reader thread decodes frames into a queue; a heartbeat thread; the main thread executes tasks one at a time
   (single GPU stream; GPU work is serialized anyway).
4. `Hello` → apply config (model roots are *not* needed: paths come resolved), set
   `torch.backends.cuda.matmul.allow_tf32` and SDPA defaults, import plugins listed in `LoadPlugins`, verify their
   manifests, reply `Ready`.
5. `Execute` → resolve `WireValue`s to Python objects (handles from the store, shm via `numpy.memmap`), call the
   node, store outputs as handles (small scalars inline), send `Result`. Exceptions map to `Failed` with
   `kind`: `torch.OutOfMemoryError` → `Oom` (after emptying the CUDA cache and evicting the pool once and retrying
   the node a single time), `UserError` → `User`, `Cancelled` → `Cancelled`, anything else → `Internal` with traceback.

### 6.3 SDK node API

```python
from leaxer_sdk import node, Ctx, UserError
from leaxer_sdk.types import Model, Conditioning, Latent, Seed, Enum, Float, Int

@node("Sampler", version="1.0", category="sampling", gpu=True, cache="memory+disk",
      resources={"models": ["model"], "vram": {"per_megapixel_mb": 900}})
def sampler(ctx: Ctx, *,
            model: Model["A"], positive: Conditioning["A"], negative: Conditioning["A"], latent: Latent["A"],
            seed: Seed, steps: Int(28, min=1, max=200, widget="slider"),
            cfg: Float(5.0, min=0, max=30, step=0.1),
            sampler: Enum(SAMPLERS, default="dpmpp_2m"), scheduler: Enum(SCHEDULERS, default="karras"),
            denoise: Float(1.0, min=0, max=1, step=0.01)) -> {"latent": Latent["A"]}:
    with ctx.models.use(model) as unet:                 # pins on GPU for the call, applies LoRA patches
        out = run_sampler(ctx, unet, ...)              # calls ctx.progress / ctx.preview / ctx.check per step
    return {"latent": out}
```

`Ctx` offers: `progress(step, total, label=None)`, `preview(latent=..., family=...) | preview(image=...)` (rate-limited),
`check()` (raises `Cancelled`), `log`, `models` (the pool), `device`, `tmp_dir`, `output_dir`, `manifest` (for savers),
`idempotency_key` (side-effect nodes), `options` (memory mode, preview rate). `leaxer-sdk manifest <package>` imports
the package, collects decorators and writes `leaxer-plugin.json` with `code_hash`.

### 6.4 Model descriptors and the model pool

```python
@dataclass(frozen=True)
class ModelDescriptor:          # what a Model<A>/Clip<A>/Vae<A> value *is*; cheap, hashable, never mutated
    family: str                 # "sdxl" | "flux1"
    component: str              # "unet" | "transformer" | "clip_sdxl" | "clip_flux" | "vae" | ...
    files: tuple[FileSpec, ...] # path + sha256 + variant (e.g. checkpoint + prefix, or clip_l + t5)
    load: LoadOptions           # compute dtype, weight storage (bf16/fp16/fp8/gguf/nf4), device policy
    patches: tuple[Patch, ...]  # LoRA patches with strengths, in application order
    sampling: SamplingSpec      # prediction (eps/v/v_ztsnr/flow), shift spec, cfg_rescale, clip layer, ...
```

The pool stores *base resources* keyed by `(files, load)` and *patched views* keyed by the full descriptor:

- **Tiers:** GPU → CPU (RAM) → dropped (re-materialised from the memory-mapped safetensors file on demand).
  Budgets come from `torch.cuda.mem_get_info` minus a reserve for activations (from the node's VRAM estimate).
- `with ctx.models.use(desc) as m:` pins the base resource on the GPU for the call, materialises patches (§7.5),
  and unpins on exit. LRU eviction never touches pinned entries; if pinned entries alone exceed VRAM the node
  fails with an `Oom` message naming the resident set.
- Residency changes are pushed as `Residency` frames for the scheduler and the queue panel.

### 6.5 Memory modes (FLUX and SDXL)

| Mode | Behaviour | Typical use |
|---|---|---|
| `gpu` | everything resident while used; LRU offload between nodes | large cards |
| `model_offload` | only the model in use is on the GPU; others go to CPU right after use (pool policy) | 12–16 GB |
| `sequential` | `diffusers.hooks.apply_group_offloading(…, offload_type="block_level", num_blocks_per_group=1, use_stream=True)` on the transformer/UNet; text encoders on CPU | 8 GB |
| `encoders_on_cpu` | CLIP/T5 run on CPU in bf16/fp32 (conditioning is cached, so this cost is paid once per prompt) | combined with any of the above |

Mode is a `LoadOptions` field that does not change numerics and is therefore excluded from cache keys. Gate D4
exercises each mode under an artificial VRAM cap (`torch.cuda.set_per_process_memory_fraction`) to emulate
8/12/16 GB cards on a larger GPU.

## 7. Core node pack (every node in REQUIREMENTS §7)

Type ids: `leaxer.core@1.0/<Name>` (Python, package `leaxer-core`), `leaxer.detect@1.0/<Name>` (Python, package
`leaxer-detect`), `leaxer.prim@1.0/<Name>` (Rust, built into the engine). `A` is an arch variable.

### 7.1 Loaders

| Node | Inputs | Outputs | Notes |
|---|---|---|---|
| LoadCheckpoint | ckpt: model(checkpoint), prediction: Enum(auto, eps, v, v_ztsnr) = auto, dtype: Enum(auto, fp16, bf16) | model: Model<A>, clip: Clip<A>, vae: Vae<A> | single-file SDXL; auto reads `v_pred`/`ztsnr` markers via the registry; missing bundled components make the corresponding output invalid at edit time (R7/R8) |
| LoadVae | vae: model(vae) | vae: Vae<A> | arch from latent channels (4 → sdxl, 16 → flux1); decoder-only flag from registry; config inferred from header shapes |
| LoadLora | model: Model<A>, clip: Clip<A>, lora: model(lora), strength_model: Float(1), strength_clip: Float(1) | model, clip | kohya, LyCORIS LoCon (incl. Tucker), LoHa, LoKr, full-diff; FLUX kohya/XLabs/diffusers/ai-toolkit; stack by chaining; appends to the descriptor's patch list |
| LoadLoraModelOnly | model, lora, strength | model | for FLUX/transformer-only LoRAs |
| LoadUpscaleModel | file: model(upscale) | upscaler: Opaque<"leaxer.core.upscale_model"> | spandrel, restricted unpickling |
| ClipSetLastLayer | clip: Clip<A>, stop_at_layer: Int(−1, min −24, max −1) | clip | ComfyUI semantics: −1 last layer, −2 penultimate (SDXL default). Documented: "clip skip 2" on SDXL equals the default |
| LoadDiffusionModel | file: model(diffusion_model), weight: Enum(auto, bf16, fp8_e4m3fn, fp8_e5m2, nf4) = auto, compute: Enum(bf16, fp16) | model: Model<A> | FLUX transformer from bf16/fp8 safetensors or GGUF (auto by file); NF4 is quantised on the fly at load |
| LoadFluxTextEncoders | clip_l: model(text_encoder), t5: model(text_encoder), device: Enum(gpu, cpu) | clip: Clip<flux1> | T5 fp16/fp8/GGUF |

### 7.2 Conditioning

| Node | Inputs | Outputs | Notes |
|---|---|---|---|
| TextEncode | clip: Clip<A>, text: String(prompt), weighting: Enum(comfy, a1111) | cond: Conditioning<A> | family dispatch; SDXL size conditioning `auto` (from the latent at sampling time) |
| TextEncodeSdxl | clip: Clip<sdxl>, text_g, text_l: String(prompt), width, height, crop_w, crop_h, target_width, target_height (Int, `0 = auto`), weighting | cond | explicit size/crop conditioning |
| TextEncodeFlux | clip: Clip<flux1>, clip_l_text, t5_text: String(prompt), guidance: Float(3.5) | cond | distilled guidance stored in the conditioning; schnell ignores it |
| FluxGuidance | cond: Conditioning<flux1>, guidance: Float | cond | set guidance on an existing conditioning |
| ConditioningCombine | a, b: Conditioning<A> | cond | both entries predicted and averaged (multi-cond) |
| ConditioningConcat | to, from: Conditioning<A> | cond | token-axis concatenation |
| ConditioningZeroOut | cond: Conditioning<A> | cond | zero negative (common for FLUX) |

Negative prompts are a second TextEncode wired into the sampler's `negative` input; with `cfg = 1` the sampler
skips the unconditional pass entirely (FLUX dev/schnell default).

### 7.3 Latent

| Node | Inputs | Outputs | Notes |
|---|---|---|---|
| EmptyLatent | family: Enum(sdxl, flux1), preset: Enum(per family), width, height: Int (step 8 for sdxl, 16 for flux1), batch: Int | latent: Latent<family> | dependent type on `family`; presets for SDXL buckets (1024², 1152×896, 1216×832, 1344×768, 1536×640 and portraits) and FLUX equivalents |
| LatentUpscale | latent, method: Enum(nearest-exact, bilinear, bicubic, area), mode: Enum(to_size, by_factor), width, height, factor | latent | hires-fix building block |
| VaeEncode | vae: Vae<A>, image: Image, tiled: Bool, tile: Int(512) | latent: Latent<A> | rejected at edit time for decoder-only VAEs |
| VaeDecode | vae: Vae<A>, latent: Latent<A>, tiled: Bool, tile: Int(512) | image: Image | NaN guard: on non-finite output re-run in fp32 once and log it |
| SetLatentNoiseMask | latent, mask: Mask | latent | inpaint: stored in the latent value, honoured by both samplers |
| LatentBatch | a, b: Latent<A> | latent | concatenates batches (sizes must match) |
| LatentFromBatch | latent, index, length | latent | slicing |

### 7.4 Sampling

| Node | Inputs | Outputs | Notes |
|---|---|---|---|
| Sampler | model, positive, negative, latent, seed, steps, cfg, sampler, scheduler, denoise | latent | denoise < 1 = img2img (steps scaled like ComfyUI: schedule for steps/denoise, run the tail) |
| SamplerAdvanced | model, positive, negative, latent, add_noise: Bool, seed, steps, cfg, sampler, scheduler, start_step, end_step, return_with_leftover_noise: Bool | latent | split passes and refiner-style chains |
| CfgRescale | model: Model<A>, multiplier: Float(0.7) | model | sets `sampling.cfg_rescale` in the descriptor |
| ModelSamplingFlux | model: Model<flux1>, shift: Enum(auto, fixed), base_shift: Float(0.5), max_shift: Float(1.15), fixed: Float(1.15) | model | auto = resolution-dependent μ computed from the latent size at sampling time |
| ModelSamplingOverride | model: Model<sdxl>, prediction: Enum(eps, v, v_ztsnr) | model | for checkpoints without markers |

Samplers: `euler, euler_ancestral, dpmpp_2m, dpmpp_2m_sde, dpmpp_sde, dpmpp_3m_sde, ddim, uni_pc`.
Schedulers: `normal, karras, exponential, sgm_uniform, simple, beta`. Implementation in §7.6.

### 7.5 Image

| Node | Inputs | Outputs | Notes |
|---|---|---|---|
| LoadImage | file: File<image/*> (image widget, allowed roots only) | image: Image, mask: Mask (from alpha) | EXIF orientation applied; key by file sha256 |
| SaveImage | images: Image, prefix: String, format: Enum(png, webp, jpeg) | — (output) | PNG embeds the manifest; filename template sanitized, confined to the output dir |
| PreviewImage | images: Image | — (output) | temp store, shown in node + viewer |
| ImageScale | image, mode: Enum(to_size, by_factor), width, height, factor, method: Enum(lanczos, bicubic, bilinear, nearest, area), crop: Enum(none, center) | image | lanczos on CPU via Pillow per item, others on GPU |
| UpscaleWithModel | upscaler, image, tile: Int(512), overlap: Int(32) | image | spandrel; tiled to bound VRAM |
| ImageCrop | image, x, y, width, height | image | |
| ImageComposite | destination, source, x, y, mask: Mask (optional), mode: Enum(normal, multiply, screen, overlay, soft_light, add), opacity | image | composite/blend |
| ImageBlend | a, b, factor, mode | image | same blend kernels |
| ApplyLut | image, lut: File(.cube, LUT picker), strength: Float(1) | image | 1D and 3D .cube, trilinear on GPU, domain min/max honoured |
| ColorAdjust | image, exposure, brightness, contrast, saturation, gamma, temperature, tint, hue | image | |
| ImageBatch | a, b | image | |

### 7.6 Masks and detailing

| Node | Package | Inputs | Outputs |
|---|---|---|---|
| LoadDetector | detect | file: model(detector) | detector: Opaque<"leaxer.detect.detector"> |
| Detect | detect | detector, image, threshold: Float(0.5), dilation: Int, crop_factor: Float(3), min_size: Int, labels: String | segs: List<Opaque<"leaxer.detect.seg">>, mask: Mask |
| LoadSam | detect | file: model(sam), device | sam: Opaque<"leaxer.detect.sam"> |
| SamSegment | detect | sam, image, segs, prompt: Enum(bbox, center_point, bbox_and_points), threshold | segs, mask |
| SegsToMask | detect | segs | mask |
| MaskGrow | core | mask, pixels: Int (negative shrinks), tapered: Bool | mask |
| MaskFeather | core | mask, radius: Float | mask |
| MaskCombine | core | a, b, op: Enum(add, subtract, intersect, max) | mask |
| CropToMask | core | image, mask, padding: Int(32), context: Float(1.5), target_long_side: Int(1024), multiple_of: Int(8) | image, mask, crop: Opaque<"leaxer.core.crop"> |
| StitchCrop | core | base: Image, patch: Image, crop, mask, feather: Int(16) | image |
| FaceDetailer | detect (subgraph) | image, model, positive, negative: Conditioning<A>, vae, detector, sam (optional), seed, steps, cfg, sampler, scheduler, denoise(0.45), feather | image, mask |

`FaceDetailer` is a shipped subgraph (`subgraphs/face_detailer.leaxer.json`), not Python: Detect → optional
SamSegment → `Loop` over the segment list: index → CropToMask → VaeEncode → SetLatentNoiseMask → Sampler →
VaeDecode → StitchCrop. Users can expand it to edit the internals (`ExpandSubgraph`).

### 7.7 Tiled upscale

| Node | Inputs | Outputs |
|---|---|---|
| TiledUpscale | image, model, positive, negative, vae, upscaler (optional), upscale_by: Float(2), seed, steps, cfg, sampler, scheduler, denoise(0.3), tile_width, tile_height: Int(1024), padding: Int(64), mask_blur: Int(16), order: Enum(linear, chess), seam_fix: Enum(none, band, half_tile, half_tile_intersections), seam_fix_width, seam_fix_denoise, seam_fix_padding, tiled_decode: Bool | image |

Upscale (model or lanczos) → tile grid with padding → per tile: crop with padding → encode → sample with
per-tile size conditioning → decode → paste with a feathered mask → seam pass (band: re-render seams with gradient
masks; half_tile: offset grid; intersections: also the crossings). Each tile is a separate `ctx.check()` and
progress unit; tile previews stream to the node.

### 7.8 Rust primitives and control (`leaxer.prim`)

`Int, Float, String, Bool` (constants with widgets) · `Seed(mode: fixed|random|increment, value)` ·
`StringTemplate(template, vars…)` with `{name}` placeholders and dynamic inputs · `StringConcat(a, b, separator)` and
list form · `Wildcard(text, seed)`: `{a|b|c}` alternatives, `{2$$a|b|c}` multi-pick, `__bank__` references to
multi-line bank files in the wildcard folder, nested expansion, comments with `#` · `RandomChoice(bank: String
multiline, seed, count) -> String | List<String>` · `Switch(index, in_0…in_n)` (lazy) · `Select(cond, a, b)` (lazy) ·
`Math(op: add|sub|mul|div|mod|pow|min|max|abs|round|floor|ceil|clamp, a, b)` generic over Int/Float · `Compare(op:
eq|ne|lt|le|gt|ge, a, b) -> Bool` · `Logic(op: and|or|not|xor)` · `ListMake(items…) -> List<T>` · `ListIndex(list,
index) -> T` (negative indexes from the end) · `ListLength(list) -> Int` · `Map`, `If`, `Loop`, `Retry` (§5.2) ·
`ToString(any scalar)` · `Note` (layout-only, no ports).

Each primitive declares `pure` (foldable) or `impure` (`Seed(random)`); all are evaluated in-process.

### 7.9 Implementation notes that carry the risk

**SDXL single-file loading (R4, R5).**
- UNet: `UNet2DConditionModel.from_single_file(path, config=<pack>/assets/configs/sdxl/unet, torch_dtype=fp16)`
  with `local_files_only=True`; configs and tokenizers are bundled in the pack (SDXL base configs are small
  public JSON files; CLIP BPE vocab/merges are MIT).
- Text encoders: diffusers' single-file helpers (`create_diffusers_clip_model_from_ldm` with the bundled CLIP-L and
  CLIP-G configs) convert `conditioner.embedders.0.transformer.*` (CLIP-L, HF naming) and
  `conditioner.embedders.1.model.*` (OpenCLIP-G: in_proj split, text_projection transpose). These helpers are
  internal API, so diffusers is pinned exactly in the lock and the loader module is the only importer.
- VAE: `AutoencoderKL.from_single_file` with the bundled SDXL VAE config (scaling 0.13025), run in bf16 when the
  GPU supports it, fp32 otherwise; VaeDecode's NaN guard re-runs in fp32.
- UNet-only checkpoints and non-SDXL files are rejected before loading using registry facts (R8).

**v-prediction and zero-terminal-SNR (R4).** `leaxer_core.sampling.denoisers`:
```python
class DiscreteSchedule:            # 1000 linear-in-sqrt betas 0.00085 → 0.012 ("scaled_linear")
    def __init__(self, zsnr: bool):
        betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
        ac = torch.cumprod(1 - betas, 0)
        sigmas = ((1 - ac) / ac) ** 0.5
        if zsnr: sigmas = rescale_zero_terminal_snr(sigmas)   # pin last alpha_bar to 4.8973451890853435e-08
        self.sigmas, self.log_sigmas = sigmas.float(), sigmas.log().float()
    def t(self, sigma):            # continuous timestep by log-sigma interpolation, fed to the UNet
        ...
class EpsDenoiser:  # x0 = x - sigma * eps
class VDenoiser:    # x0 = x/(s^2+1) - v * s/sqrt(s^2+1); input scaled by 1/sqrt(s^2+1)
class FlowDenoiser: # x0 = x - sigma * v; input unscaled; timestep = sigma (FLUX expects t*1000 internally)
```
Noise scaling at the first step uses `n·√(1+σ²)` when sampling from pure noise (σ_max ≈ 4519 under ztsnr), so the
first model input has unit variance. `karras`/`exponential` use the model's `sigma_min/sigma_max`, so ztsnr schedules
start at the true terminal sigma. CFG rescale converts cond/uncond denoised outputs to v-space, rescales by the
std ratio and mixes by the multiplier (default 0.7), as in Lin et al. 2023.

**Text encoding parity (R5).** CLIP-L and CLIP-G both take hidden state −2 **without** the final layer norm;
CLIP-L pads with the end token (49407), CLIP-G pads with 0; pooled = projected CLIP-G pooled output of the first
chunk; prompts longer than 75 tokens are chunked and concatenated on the token axis; `BREAK` pads the current
chunk. The weighting parser handles `(word)` ×1.1, `(word:1.25)`, `[word]` ÷1.1, nesting and `\(` escapes. Weights
are applied ComfyUI-style (`(z − z_empty)·w + z_empty`) by default or A1111-style (multiply, then restore the
original mean) when `weighting = a1111`. `ClipSetLastLayer` changes the hidden-state index for both encoders.
SDXL time ids `[orig_h, orig_w, crop_top, crop_left, target_h, target_w]` default to the latent size × 8 and 0 crops.

**LoRA engine (R6)** — `leaxer_core.lora`:

```python
@dataclass(frozen=True)
class Patch:                       # one target parameter
    target: str                    # diffusers parameter name, e.g. "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q.weight"
    rows: slice | None             # for fused targets (FLUX qkv): which output rows this patch touches
    kind: str                      # "lora" | "locon_tucker" | "loha" | "lokr" | "diff" | "dora"
    tensors: tuple[str, ...]       # keys in the LoRA file (loaded lazily from mmap)
    alpha: float | None; rank: int
    strength: float                # strength_model or strength_clip
```

1. **Parse** the file by suffix family into per-module records (`lora_down/lora_up/alpha` incl. conv 3×3 down +
   1×1 up, optional `lora_mid` (Tucker); `hada_w1_a/b, hada_w2_a/b`, optional `hada_t1/t2`; `lokr_w1` or `lokr_w1_a/b`,
   `lokr_w2` or `lokr_w2_a/b`, optional `lokr_t2`; `diff/diff_b`; `dora_scale`).
2. **Map module names to target parameters** using a per-family index built once per loaded model:
   - kohya/LyCORIS SDXL UNet names come in LDM form (`lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q`)
     or diffusers form (`lora_unet_down_blocks_1_attentions_0_…`). The LDM → diffusers parameter map is generated by
     **tracing diffusers' own `convert_ldm_unet_checkpoint`**: feed it a dict of empty meta tensors keyed by every LDM
     key of the checkpoint and record where each object lands (renames keep tensor identity). No hand-written
     tables, and it tracks diffusers upgrades automatically.
   - Text encoders: `lora_te1_*` → CLIP-L modules, `lora_te2_*` → CLIP-G modules, matched through an
     "underscored module name → real module name" index built from `named_modules()`.
   - FLUX: kohya `lora_unet_double_blocks_N_img_attn_qkv` / `single_blocks_N_linear1` (fused → row slices of
     `to_q/to_k/to_v` and `proj_mlp`), XLabs (`double_blocks.N.processor.qkv_lora1…`), diffusers/ai-toolkit
     (`transformer.transformer_blocks.N.attn.to_q.lora_A` PEFT naming, `lora_A/lora_B`). Tables mirror diffusers'
     `lora_conversion_utils` functions, kept in one module with the slice arithmetic.
   - **Every unmatched key is reported**; a LoRA with unmatched UNet/TE keys loads with a warning listing them and
     the gate requires zero unmatched keys for the sample files.
3. **Apply** when the pool materialises a patched view on the GPU:
   - plain fp16/bf16/fp32 weights: compute `ΔW` in fp32 on the GPU (LoRA `up@down·α/r`, Tucker via `einsum`, LoHa
     `(w1a@w1b)⊙(w2a@w2b)·α/r`, LoKr `kron(w1, w2)`), add with strength, cast back; the unpatched base stays in CPU RAM
     (or is re-read from the mmap) so switching strengths never accumulates error;
   - fp8 and GGUF weights: patches are applied on the fly inside the casting/dequant hook
     (`W = dequant(Wq) + ΔW`) with `ΔW` cached on the GPU in bf16 for the call — no requantisation, no drift.
   - Separate model/clip strengths come from the two patch lists in the descriptor; stacking is list order.

**VAE handling (R7).** VAE config is inferred from the header (block channel widths from
`decoder.up.N.block.0.conv1.weight` shapes, layers per block from key counts, latent channels from `conv_in`), so
non-standard decoders load. If `encoder.*` keys are absent the model is built with the encoder on the meta device
and marked `encoder: absent`; VaeEncode on it is a compile-time error that suggests using the checkpoint's VAE for
encoding. Tiled encode/decode uses diffusers' `enable_tiling` with the node's tile size and overlap.

**Samplers and schedulers (R4).** Vendored from k-diffusion (MIT, attribution kept) and adapted to Leaxer's
denoisers and CPU noise: `euler`, `euler_ancestral` (with the rectified-flow variant for flow models),
`dpmpp_2m`, `dpmpp_2m_sde` (midpoint), `dpmpp_sde`, `dpmpp_3m_sde`, `ddim` (deterministic, equivalent to Euler in
the σ parametrisation, η = 0), `uni_pc` (bh1/bh2 from the UniPC paper's reference code, MIT). Schedulers:
`normal` (uniform in timestep), `karras` (ρ = 7), `exponential`, `sgm_uniform`, `simple` (uniform stride over the
model's sigma table), `beta` (α = β = 0.6). `SamplerAdvanced` slices the schedule by step indices, adds noise only
if asked and can return leftover noise. Inpainting with a noise mask blends the known region back at every step
from the re-noised original.

**FLUX loading (R9).**
- Transformer: Leaxer's loader builds `FluxTransformer2DModel` from the bundled dev/schnell config
  (`guidance_embeds` true for dev, false for schnell, chosen from registry facts) on the meta device, converts the
  state dict with diffusers' `convert_flux_transformer_checkpoint_to_diffusers` over a lazily memory-mapped
  safetensors view, then assigns parameters:
  - **bf16**: as is.
  - **fp8 (e4m3fn / e5m2)**: Linear weights stay in fp8 storage; norms, biases, embeddings and modulation scales —
    which fp8 single files also store as fp8 — are upcast to bf16 at load; `apply_layerwise_casting(storage=fp8,
    compute=bf16, skip_modules_pattern=model._skip_layerwise_casting_patterns)` handles the per-layer upcast. A
    `scaled_fp8` marker switches to per-tensor `scale_weight` multiplication inside the hook.
  - **GGUF**: `FluxTransformer2DModel.from_single_file(path, config=<pack config>,
    quantization_config=GGUFQuantizationConfig(compute_dtype=bf16))`; if the gate finds a conversion it cannot
    handle, Leaxer's own path does the conversion on dequantised tensors for the few fused/swapped tensors and keeps
    the rest as `GGUFParameter`.
  - **NF4**: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=bf16)` from
    the bf16/fp8 source (optional extra).
- Text encoders: CLIP-L via `CLIPTextModel` (bundled config); T5-XXL via `T5EncoderModel` from a bundled
  `t5-v1_1-xxl` encoder config and sentencepiece model. fp8 T5 keeps fp8 storage with bf16 compute (layerwise
  casting); GGUF T5 is built on the meta device and its linears are swapped for diffusers' `GGUFLinear` so it stays
  quantised in VRAM (avoids a full dequantise to ~9 GB). T5 never runs in fp16.
- Autoencoder: `AutoencoderKL` with the bundled FLUX AE config (16 latent channels, scaling 0.3611, shift 0.1159,
  no quant convs).

**Flow-matching sampling.** Latents are kept unpacked (`[B,16,H/8,W/8]`) in Leaxer values; the FLUX model wrapper
packs 2×2 patches and builds `img_ids/txt_ids` per call, so latent nodes (upscale, noise mask, batch) stay generic.
σ schedule: `σ(t) = eᵘ / (eᵘ + (1/t − 1))` over the model's 10 000-entry table; μ from `ModelSamplingFlux` (auto =
resolution-dependent with base 0.5 / max 1.15 over 256…4096 image tokens; fixed otherwise). Default for schnell:
fixed μ = 1.0, matching ComfyUI. Guidance (dev) is passed as the distilled guidance embedding; `cfg` stays 1.
img2img uses `σ·n + (1−σ)·x0` starting at the denoise-selected σ; masked inpaint uses the same noise-mask blend.

### 7.10 Live previews

Latent → RGB with a per-family linear map (`rgb = latent·W + b`; 4×3 for SDXL, 16×3 for FLUX) computed on the
GPU from the current x0 estimate, clamped, converted to RGB8 at latent resolution. The matrices are **fitted by
Leaxer** (`tools/fit_preview_factors.py`: least squares between latents and their VAE decodes, downsampled) and
shipped as data, not copied from other projects. If a TAESD/TAEF1 decoder (MIT) is present in a model folder, the
node may opt into it for sharper previews.

## 8. UI architecture (every item in REQUIREMENTS §8)

### 8.1 Design tokens (`leaxer-tokens`)

One crate, no GPUI dependency, plain data:

```rust
pub enum Color { Background, Canvas, SurfaceSunken, Surface, SurfaceRaised, Field, Foreground, Muted, Faint,
                 Border, BorderHover, BorderActive, Accent, OnAccent, AccentHover, AccentPressed,
                 Ok, Warn, Error, Label1, /* … */ Label8, Grid, GridMajor, Wire, WireHover, Marquee }
pub const fn rgba(c: Color) -> Rgba;                              // the only colour literals in the codebase
pub const SURFACE_LADDER: [Color; 4] = [Color::Background, Color::Surface, Color::SurfaceRaised, Color::Field];
pub fn step(c: Color, n: i8) -> Color;                           // hover = +1, pressed = +2, clamped
pub enum Radius { None, Small, Medium, Large, Full }   pub const fn radius(r: Radius) -> Rem;
pub enum Space { S0, S1, S2, S3, S4, S6, S8 }          pub const fn space(s: Space) -> Rem;
pub enum Size { ControlSm, Control, ControlLg, RowNode, HeaderNode, PortDot, PortHit, IconSm, Icon, PanelMin, … }
pub enum Elevation { Flat, Popup, Dialog, Drag }       pub const fn shadow(e: Elevation) -> Shadow;
pub enum TypeRole { Ui, UiSmall, UiSmallStrong, Value, Title, Mono }  pub const fn type_spec(r: TypeRole) -> TypeSpec;
pub enum State { Normal, Hover, Pressed, Selected, Disabled, Focused }
pub fn state_recipe(base: Color, s: State) -> StateRecipe;         // fill/ink/border; disabled opacity; selection wash
pub enum Motion { Fast, Pop, Sweep, None }             pub const fn motion(m: Motion) -> MotionSpec; // duration + easing
pub enum SocketKind { Model, Clip, Vae, Conditioning, Latent, Image, Mask, Int, Float, String, Bool, Seed,
                      List, Opaque, File, Audio, Video, Any }
pub const fn socket(k: SocketKind) -> Color;                     // socket palette per data type
pub mod canvas { pub const ZOOM_MIN: f32; pub const ZOOM_MAX: f32; pub const LOD_FULL_MIN: f32;
                 pub const LOD_COMPACT_MIN: f32; pub const WIRE_WIDTH: Rem; pub const SNAP_RADIUS: Rem;
                 pub const MARQUEE_FILL_OPACITY: f32; pub const GHOST_OPACITY: f32; … }
pub mod interaction { pub const UNDO_COALESCE: Duration; pub const CANCEL_DEADLINE: Duration; … }
pub mod fonts { pub const INTERFACE: &str = "Inter"; pub const MONO: &str = "Geist Mono"; }
```

- Dark theme only. The colour values are Leaxer's own palette (dark, low-chroma surfaces, one accent hue, six
  distinguishable socket hues), ported once into this module.
- `leaxer-ui::theme` maps tokens onto gpui-kit's `Theme::global_mut(cx)` (all `ThemeColor` fields, `radius`,
  `radius_lg`, `font_family`, `font_size`, `mono_font_family`, `mono_font_size`) at start-up, so stock gpui-kit
  components inherit the look. Fonts are embedded and registered with `TextSystem::add_fonts`.
- `tools/lint-tokens.sh` rejects `px(<digit>`, `rems(<digit>`, `rgb(`/`hsla(`/hex literals and `Duration::from_*(<digit>` outside
  `leaxer-tokens` — a grep lint run before each commit, not a test suite.

### 8.2 Application shell and dock

- One window; gpui-kit `Root` → title bar → `DockArea`. Center: graph tabs (one `GraphCanvas` per open graph;
  App mode toggle per tab). Right: Inspector. Bottom: Queue and Log console (tabs). Left: Model browser.
  Output viewer/gallery: a dock panel, by default stacked with the Inspector, detachable.
- Panels implement gpui-component's `Panel`; Leaxer persists its own layout description (panel ids, positions,
  sizes) in the app config and rebuilds the dock from it (no reliance on an unverified serialisation API).
- Responsive rules for ~900 px wide windows: left dock collapses to an icon rail, inspector becomes an overlay
  sheet, bottom dock defaults collapsed with a status strip (queue progress + last log line). ~2000 px: all
  panels open. Checked at scale 1.0 and 1.5.

### 8.3 Node canvas

```text
GraphCanvas (Entity)
 ├─ state: Viewport { pan: Vec2 (rem), zoom: f32 }, GestureState, hover, ghost offsets, LOD band,
 │         widget state cache (NodeId → widget entities, created lazily for visible full-LOD nodes)
 ├─ geometry: NodeGeometry per node, computed from Document + catalog + tokens (never from GPUI layout)
 ├─ index: uniform grid over node rects, reroutes and port anchors (graph space) — culling + hit tests
 └─ render():
     1. background canvas(): grid, frames (behind), marquee
     2. wires canvas(): batched stroke paths per socket colour (+ hover/selected/dragged-wire paths)
     3. visible nodes: absolutely positioned elements at (pos − pan)·zoom·rem_base, each inside WithRemSize(rem_base·zoom)
          full LOD   : header, port rows with real widgets, preview thumbnail, progress bar, error badge
          compact LOD: header + painted row labels and values (no widget entities)
          silhouette : coloured header bar + body rect only
     4. overlays: port tooltips, add-node palette, drag ghost, snap highlight
```

- **Zoom (R1).** `WithRemSize` is a small custom `Element` that calls `window.with_rem_size(Some(base·zoom))` around
  its child's `request_layout`, `prepaint` and `paint`. Everything sized in rems (Leaxer tokens, gpui-kit heights and
  text) scales; px-based gpui-kit paddings/borders do not, which is acceptable inside the full-LOD band
  (`LOD_FULL_MIN` ≈ 0.6 … `ZOOM_MAX` ≈ 2.0). If the gate screenshots show unacceptable distortion, the fallback is
  Leaxer-owned rem-only controls for slider/number/toggle/select/seed, keeping gpui-kit `Input` for text.
  Zoom anchors at the cursor; pinch and ctrl+wheel zoom; wheel pans; middle-drag and space+drag pan.
- **Geometry.** `NodeGeometry { rect, header, rows: Vec<RowGeom { port, y, h, anchor_in, anchor_out }>, preview }`
  computed from token sizes (header height, row height, widget heights per kind, prompt rows resizable via
  `layout.rows[port].h`). Wires, snapping, culling, marquee and LOD use only this, so they work before (and
  without) building node elements.
- **Wires (R2).** Cubic Béziers with horizontal tangents; one `PathBuilder::stroke(WIRE_WIDTH·zoom)` per socket
  colour containing all visible wires of that colour as subpaths; hovered/selected/invalid wires drawn in their
  own paths on top. Wires through reroutes are chains of segments. Culling by control-polygon bounding box.
  Below the compact band wires are straight segments.
- **Hover/selection states** use `state_recipe`: node border Border → BorderHover → BorderActive (selected),
  selection wash on header, wire hover highlights both ports.
- **Ports and snapping.** While dragging a wire, the canvas queries the grid index for port anchors within
  `SNAP_RADIUS` and filters by `graph::types::can_connect(from_type, to_type, node_signature)` — incompatible
  ports dim and never snap. Dropping on empty canvas opens the add-node palette filtered to compatible inputs/
  outputs and auto-connects the chosen node.
- **Preview thumbnails** in nodes: `img(ImageSource::Render(Arc<RenderImage>))` updated from the latest preview
  frame; the previous image is released with `window.drop_image` (R14). RGB8 → BGRA conversion happens on a
  background thread; the UI only swaps an `Arc`.
- **Per-node progress and errors:** header progress bar (step/total), "cached" badge for hits, running pulse
  (Motion::Sweep), error state with Error-coloured border and a badge whose tooltip shows the message and a
  "show in log" action.
- **Viewport culling:** only nodes whose rect intersects the viewport (plus a margin) are turned into elements;
  widget entities for nodes off-screen for a while are dropped (state lives in the document). 1000+ nodes cost
  only index queries per frame.
- **Frames/groups:** layout-only rectangles with a title, drawn behind nodes; dragging the title moves contained
  nodes; `CollapseToSubgraph` is offered from the selection context menu.
- **Reroutes:** double-click a wire inserts a reroute point (`AddReroute`), drag moves, delete reconnects.

### 8.4 Gesture state machine (R3)

```rust
enum Gesture {
    Idle,
    Pan { start_mouse: Point, start_pan: Vec2 },
    Marquee { start: Point, current: Point, additive: bool, subtractive: bool },
    DragNodes { ids: Vec<NodeId>, start: Point, delta: Vec2 },          // ghost offset; one MoveNodes op on release
    DragWire { from: PortRef, dir: In|Out, current: Point, snap: Option<PortRef>, detached: Option<Link> },
    DragReroute { id: RerouteId, start: Point, delta: Vec2 },
    DragFrame { id: FrameId, start: Point, delta: Vec2, members: Vec<NodeId> },
    ResizeRow { node: NodeId, port: PortName, start_h: f32 },
    Widget,                                                               // a widget owns the pointer; canvas ignores input
}
```

Rules: mouse-down is routed by hit priority (widget slot > port > reroute > node header/body > frame title > empty
canvas). Every widget slot stops propagation on mouse-down and sets `Gesture::Widget` until mouse-up, so a slider
drag can never move a node. During a gesture the canvas installs window-level mouse-move/up listeners so drags
continue outside the element. **Esc** in any non-Idle state restores the pre-gesture state (ghost discarded, wire
re-attached) without touching the document. Gesture end emits exactly one `Transaction` (one undo step).

Keyboard: ctrl+z / ctrl+shift+z (undo/redo), ctrl+c / ctrl+v / ctrl+d (copy/paste/duplicate), delete/backspace,
ctrl+a, tab or double-click (add-node palette), F (frame selection), ctrl+enter (queue), Esc (cancel gesture or
close palette).

Copy/paste: the clipboard carries a graph fragment (nodes, internal links, layout, subgraphs used) as JSON with a
Leaxer marker; paste remaps ids, offsets to the cursor and is one transaction.

### 8.5 Node widgets (all app-provided kinds)

| Kind | Element | Value |
|---|---|---|
| slider | Leaxer slider (rem-sized) with inline value; shift = fine, ctrl = coarse | Int/Float |
| number | gpui-kit number input with drag-to-scrub label | Int/Float |
| text | gpui-kit `Input` | String |
| prompt | gpui-kit multi-line input with weight highlighting and ctrl+up/down to adjust `(word:w)`; resizable row | String |
| select | gpui-kit select / dropdown | Enum |
| toggle | gpui-kit switch | Bool |
| seed | number + mode select (fixed/random/increment) + "dice" button | Seed |
| color | swatch + gpui-kit colour picker popover | Color |
| image | thumbnail + "choose…" + drop target; files copied/linked into the input store | FileRef |
| mask_painter | thumbnail; edit opens the Output viewer in mask mode (brush, erase, size, feather) and saves a PNG mask | FileRef |
| curve | small canvas editor with draggable points (monotone cubic) | Curve |
| file / model | searchable picker over the registry or an allowed root, filtered by kind/arch; shows variant badges (v-pred, ztsnr, fp8, Q4_K_S, decoder-only) | FileRef / ModelRef |

Every widget edit becomes `SetInput` with a `merge_key` so drags and typing are single undo steps.

### 8.6 Panels

- **Inspector:** selected node's title, type and version (upgrade button when a newer version exists), all inputs
  with the same widgets at full size, port types, cache status, last run time, error details; multi-selection
  edits common inputs.
- **Output viewer/gallery:** zoom/pan image viewer (fit, 1:1, pixel grid at high zoom), batch strip, manifest
  side sheet (seeds, models, timings), **compare** (side-by-side with linked zoom, swipe divider, difference
  view), gallery as a virtual grid over indexed manifests (filter by graph, job, date), "restore graph" from any
  output, drag a PNG onto the canvas to restore.
- **Queue:** jobs with state, per-node progress, ETA from step rates, cancel, re-run, move up/down, worker
  status (environment, resident models, VRAM bar from `Residency`), restart worker.
- **Model browser:** virtualised table (name, kind, arch, variant badges, size, hash state, root), detection
  reason on hover, filters, drag onto the canvas creates the right loader node; unsupported files greyed with the reason.
- **Log console:** virtual list of engine and worker lines (level, source, time), filter/search, copy, jump from a
  node error to its log lines.

### 8.7 App mode

Toggle per graph tab. A form is generated from `interface.inputs` (label, widget kind, constraints taken from the
bound node input's manifest entry) plus a Run button and an output area bound to `interface.outputs`. Form edits
are ordinary `SetInput` operations on the bound nodes, so the canvas and the form never diverge. The same interface
drives MCP recipe tools (§9).

### 8.8 Core ↔ UI bridge

The UI subscribes to `CoreEvent`s through a channel drained on the GPUI foreground executor; document events
invalidate geometry for touched nodes only; job events update per-node status maps; previews swap images. The UI
never blocks on the engine: all `Session` calls that can wait (queue, model scan) are spawned.

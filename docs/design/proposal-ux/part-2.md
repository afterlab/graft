<!-- proposal-ux, part 2 of 3; continued from part-1.md -->

## 4. Compile, execution and scheduling

### 4.1 Compile pipeline (`leaxer_core::compile`)

~~~rust
pub fn compile(doc: &Document, req: RunRequest, cat: &Catalog, reg: &dyn ModelTypes,
               seeds: &mut SeedState) -> Result<Plan, Vec<Diagnostic>>;
pub struct RunRequest { pub targets: Targets,            // AllOutputs | UpTo(NodeId) | Interface
                        pub overrides: Vec<Override>,    // CLI --set, app-mode form, recipe tool args
                        pub batch_count: u32 }
~~~

1. **Resolve and migrate** node types against the catalog; unknown types become a diagnostic with the
   plugin name ("Install or enable plugin ‘foo’").
2. **Inline subgraph calls** (functions), except bodies of `Map`, `Loop` and `Retry`, which stay as
   sub-plans executed by the runtime.
3. **Type inference**: unify type and architecture variables per node, resolve `Of(port)` through the
   registry, insert coercions, mark auto-mapped inputs. Conflicts are diagnostics on the exact port.
4. **Prune**: walk back from targets (output nodes, interface outputs, or the "Run to here" node); `If`
   with a constant condition keeps one branch; lazy inputs are kept but marked lazy.
5. **Fold constants**: every Rust primitive whose inputs are constant is evaluated now (math, templates,
   wildcards, switches, list ops), so the plan sent to workers contains only real work and the manifest
   records the folded strings ("a knight in a misty forest, dynamic pose").
6. **Resolve seeds**: `Fixed` uses the value, `Random` draws from the OS RNG, `Increment` reads and bumps
   `runtime.seed_counters`. Resolved seeds are recorded per job and per batch item.
7. **Cache keys** (Merkle): `key = blake3(type id ‖ impl version ‖ canonical(resolved const inputs) ‖
   upstream keys by port ‖ model sha256 or fingerprint ‖ arch bindings)`. Layout, titles and node ids are not
   part of the key, so moving or renaming never invalidates. Side-effect nodes get no key.
8. **Cache lookup**: memory index (values resident in a worker or inline), then disk index. Hits are marked
   `Cached` and their upstream is pruned unless something else needs it.
9. **Partition and schedule** into a `Plan` (4.3).

### 4.2 Values at run time

`leaxer-engine` keeps a `ValueStore`: `CacheKey → Location` with `Inline(Value)`, `Worker { worker, handle,
ty }`, `Disk(path)` or `Shm(name)`. Tensors stay in the worker that produced them; Rust routing primitives
(`Switch`, `If`, `ListIndex`, `ListMake`) move *handles*, not data, so a switch between two images never
copies pixels. Data leaves a worker only to be saved or previewed by the host, to cross to another
environment's worker (shared memory, GPU→CPU→GPU, the Windows-safe path), or to be written to the disk
cache (nodes with `Caching::MemoryAndDisk`: sampler latents, decoded images, upscales; stored as
safetensors under `cache/ab/cd/<key>.safetensors`, LRU-capped, default 20 GB, configurable).

### 4.3 Scheduler

Input: the pruned, typed DAG. Output: an ordered list of `Segment`s, each either inline Rust work or one
`Execute` batch for one worker.

- **Executor assignment.** Rust primitives run inline. Worker nodes run in the worker of their plugin's
  environment (one worker per environment, R§4). Each node's `Resources.device` and model inputs are known.
- **GPU chains stay together.** A maximal connected run of nodes in the same environment whose edges carry
  GPU-resident types (`Model`, `Clip`, `Vae`, `Conditioning`, `Latent`, `Image` between GPU nodes) is
  one segment and one `Execute`: loader → encode → sample → decode never crosses a process boundary, which
  is mandatory on Windows where CUDA IPC does not exist.
- **Swap-aware order.** Among ready segments/tasks, pick by score: +resident models it needs (from the
  latest `Models` report), +same model set as the previous task, −bytes that would have to be evicted,
  −pinned models it would evict; ties by topological order. A FLUX base pass feeding an SDXL detail pass
  therefore finishes every FLUX-dependent task (including all batch items) before SDXL loads, and the
  next job in the queue that uses the same SDXL checkpoint runs while it is still resident.
- **VRAM budgeting.** Before dispatching a segment the scheduler estimates need from `VramEstimate` (base +
  per megapixel × pixels + per batch) plus model sizes not yet resident; if the worker's free VRAM is
  short it sends `Models { op: Offload/Unload }` for least-recently-used, unpinned models first. The worker
  model manager (5.4) remains the authority; estimates only order work and pre-empt obvious OOMs.
- **Batches and lists.** `batch_count` creates N jobs (each with its own seeds); a node's internal batch
  size is a tensor dimension. Auto-mapped list inputs expand into per-item tasks with per-item cache keys,
  so editing item 3 of a list re-runs item 3 only.

### 4.4 Job lifecycle, progress and previews

~~~rust
pub enum JobState { Queued, Compiling, PreparingEnv { step: String, progress: Option<f32> },
                    StartingWorker, Running { node: NodeId, step: u32, total: u32 },
                    Completed, Failed(JobError), Cancelled }
pub enum NodeRunState { Idle, Queued, Cached, Running { step: u32, total: u32 }, Done { seconds: f32 },
                        Failed(NodeError), Skipped }
~~~

- Queued jobs hold an immutable snapshot of the graph; editing while a job waits never changes it.
- The engine publishes `EngineEvent`s on a broadcast channel: job state, node run state, progress, preview
  frames, worker state, model residency, log lines. The UI maps them to entities; MCP maps them to
  progress notifications; the CLI prints them.
- Previews: the worker converts the current denoised latent to RGB with a per-architecture linear map
  (4×3 for SDXL, 16×3 for FLUX, plus bias), downsamples to ≤ 256 px on the GPU, sends RGB8 at most every
  `PreviewSpec.min_interval_ms` (default 120 ms). The host turns it into a BGRA image for the node
  thumbnail and the viewer's "live" slot. If TAESD-family tiny decoders are present in a model folder, the
  user can pick "High-quality previews" (decoded at the same throttle).
- Per-step progress comes from the sampler callback; other long nodes (tiled VAE, upscale, detailers)
  report coarse progress through the same `ctx.progress()`.

### 4.5 Control flow at run time

Implemented in `leaxer-engine::control` on top of the same scheduler:

- **Map** (`core@1.0/Map`, body = subgraph with one item input): runs the body per item, cached per item.
- **If** (`core@1.0/If`): evaluates `condition` first; only the chosen lazy branch is scheduled.
- **Loop** (`core@1.0/Loop`, body with carried state and `i`): runs `count` iterations or until the body's
  `stop` output is true; each iteration's keys chain from the previous one.
- **Retry** (`core@1.0/Retry`, body outputs `value` and `accept: Bool`): runs the body with
  `attempt` and a derived seed (`base_seed + attempt` or random, recorded), stops at the first accepted
  value or after `max_attempts` (then outputs the last value and a `gave_up` flag, or fails, per setting).
  This is how "generate → QA check → new seed if rejected" is built without hacks; the QA check is any
  sub-graph that yields a `Bool`.

### 4.6 Cancel, crash, idle and OOM

- **Cancel**: the engine sends `Cancel`; the SDK sets a flag checked at every `ctx.progress()` and every
  sampler step and raises `Cancelled` inside the node. If the worker has not answered `JobEnd(Cancelled)`
  within 5 s (configurable), the supervisor kills it — reliable cancel even for uncooperative code; the
  worker restarts on demand and its handles are invalidated in the `ValueStore`.
- **Crash**: unexpected exit or broken pipe → job fails with `JobError::WorkerCrashed { exit, last_stderr }`,
  the node that was running turns red with the last stderr lines, and the queue continues with the next job
  (which restarts the worker).
- **Hang**: no heartbeat for 30 s while busy → "Worker not responding" with Wait / Kill actions.
- **Idle**: no work for `idle_timeout` (default 10 min) → `Shutdown` (frees all VRAM). The status-bar VRAM
  meter offers "Unload models" (cooperative) and "Stop worker" (kill) at any time.
- **Out of memory**: the SDK catches CUDA OOM, frees caches and reports `ErrorKind::OutOfMemory`. The
  engine retries the task once after unloading every unpinned model not needed by it; if it still fails the
  error carries a `SuggestedFix` (tiled VAE, lower memory mode) the user can apply with one click.

### 4.7 Side-effect nodes

`side_effect: true` nodes (none in the prototype's library; uploads and posts are product scope) are never
cached, are excluded from normal runs, and execute only through "Approve output" in the viewer (or an
approved MCP request), with an idempotency key `blake3(job id ‖ node id ‖ input keys)` recorded in the
output index so a repeated approval cannot post twice. Save Image is an ordinary output node.

---

## 5. Python worker, SDK and the core node pack

### 5.1 Environments (uv)

- The app locates uv (bundled binary in the product; the installed one during development; overridable
  with `LEAXER_UV`) and installs a uv-managed CPython 3.13 into `<data>/python`
  (`UV_PYTHON_INSTALL_DIR`); system Python is never used.
- A plugin ships `pyproject.toml` + `uv.lock`. Plugins whose locks agree on every shared package are
  *compatible* and share one environment: the engine writes a small aggregate project into
  `<data>/e/<8hex>/` (path dependencies on each plugin), runs `uv lock` then `uv sync --frozen`, and keys the
  environment by the hash of the resolved lock. The prototype has one plugin, hence one environment.
- PyTorch comes from the CUDA wheel index configured per platform in the lock (`[tool.uv.sources]` with
  platform markers); CPU-only and macOS resolve to their default wheels. `LEAXER_TORCH_INDEX` overrides.
- Environment setup is a visible job state (`PreparingEnv` with uv's progress parsed into a bar and the
  download size stated) and requires the user's go-ahead on first run (it downloads gigabytes). Workers of
  an environment are stopped before it is re-synced (Windows file locking).
- Workers run with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`: a node can never silently download.
  Every config and tokenizer a node needs ships with the plugin (5.8).

### 5.2 Worker runtime (`python -I -X utf8 -m leaxer_sdk.worker`)

- Startup: claim fd 1 for frames, redirect fd 1 to stderr, read `Hello`, import plugin entry modules,
  verify every manifest node has an implementation and its source hash matches (warn if stale), report
  `Ready` with torch/CUDA/device info.
- One reader thread decodes frames into a queue (so `Cancel` is seen while a node runs); the main thread
  executes `Execute` batches task by task; a heartbeat thread writes `Heartbeat`; a writer lock serialises
  frames.
- Exits when stdin reaches EOF (the app died) — the universal parent-death rule on every platform, backed
  by OS process-group/Job Object cleanup on the host side (8).
- Global torch settings for ComfyUI-class speed: SDPA attention (diffusers' default processors), TF32
  matmul allowed, `torch.backends.cudnn.benchmark = True` for fixed-size loops, `torch.inference_mode()`
  around every node, models kept resident between jobs by the model manager.

### 5.3 SDK for node authors

The decorators are the source of truth for authors; `python -m leaxer_sdk.manifest <plugin-dir>` writes the
static `leaxer-plugin.json` the app reads (committed with the plugin). The SDK refuses to load if the
committed manifest's `source_hash` disagrees with the decorated sources, so the two cannot drift silently.

~~~python
from leaxer_sdk import node, In, Out, Ctx, T, W, Resources, Vram

@node(
    "Sampler", version="1.0", category="Sampling",
    inputs=[
        In("model", T.Model("$A")), In("positive", T.Conditioning("$A")),
        In("negative", T.Conditioning("$A"), optional=True), In("latent", T.Latent("$A")),
        In("seed", T.Seed, default={"mode": "random", "value": 0}, widget=W.Seed()),
        In("steps", T.Int, default=28, widget=W.Slider(1, 150, 1)),
        In("cfg", T.Float, default=5.0, widget=W.Number(0, 30, 0.1, decimals=1)),
        In("sampler", T.Enum("sampler"), default="euler_ancestral",
           widget=W.Select(SAMPLERS, by_arch={"flux1": FLUX_SAMPLERS})),
        In("scheduler", T.Enum("scheduler"), default="karras",
           widget=W.Select(SCHEDULERS, by_arch={"flux1": FLUX_SCHEDULERS})),
        In("denoise", T.Float, default=1.0, widget=W.Slider(0, 1, 0.01)),
        In("cfg_rescale", T.Float, default=0.0, widget=W.Slider(0, 1, 0.05), advanced=True),
    ],
    outputs=[Out("latent", T.Latent("$A"))],
    resources=Resources(models=["model"], vram=Vram(base_mb=900, per_megapixel_mb=1100)),
    preview="latent", caching="memory_and_disk",
)
def sampler(ctx: Ctx, model, positive, negative, latent, seed, steps, cfg,
            sampler, scheduler, denoise, cfg_rescale):
    with ctx.models.use(model) as denoiser:          # pins on GPU for the call
        out = sample(denoiser, positive, negative, latent, seed=ctx.seed("seed"), steps=steps,
                     cfg=cfg, sampler=sampler, scheduler=scheduler, denoise=denoise,
                     cfg_rescale=cfg_rescale, on_step=ctx.step_callback(preview="latent"))
    return {"latent": out}
~~~

`Ctx` provides: `progress(step, total, message=None, preview=None)` (also the cancellation point),
`step_callback(...)`, `seed(port)` and `batch_seeds(port, n)`, `arch(var)`, `models` (5.4), `log`,
`temp_dir`, `output_dir`, `manifest_json()` (for Save), `device` and `dtype` policy. Values: `Image` is a
float32 `[B,H,W,C]` tensor in 0..1, `Mask` `[B,H,W]`, `Latent` a small dataclass (`samples [B,C,h,w]`, optional
`noise_mask`, `arch`, `batch_seeds`). `Opaque` values are arbitrary Python objects that stay in the worker.

### 5.4 Model manager (`ctx.models`)

~~~python
handle = ctx.models.load(model_arg, loader=load_sdxl_unet, kind="unet", est_bytes=...)  # cached by sha256+variant
with ctx.models.use(handle, device="cuda") as m:   # pin for the call; moves up the tiers as needed
    ...
ctx.models.pin(handle) / unpin(handle) / offload(handle, tier="cpu") / unload(handle)
~~~

- Entries: key = `(sha256, variant)` where variant captures dtype, quantisation and applied LoRA patch set;
  bytes per tier; last use; pin count.
- Tiers: **GPU** (resident) → **CPU** (pageable or pinned RAM; pinned only below a RAM budget, since large
  pinned allocations fail on some Windows drivers) → **mmap** (weights dropped, reloaded lazily from the
  safetensors file; cheap for safetensors, expensive for GGUF dequant caches) → **unloaded**.
- Eviction: LRU among unpinned entries until the requested bytes fit under `vram_budget = total −
  reserve` (reserve default 1 GB, configurable). Reports `Models` after every change so the scheduler and
  the VRAM meter stay truthful.
- Memory modes per FLUX/SDXL model (5.8): `gpu` (resident), `model_offload` (whole module moves to GPU in
  `use()` and back after), `sequential` (diffusers `apply_group_offloading` at block or leaf level with CUDA
  streams), plus encoder placement `gpu|cpu`. `auto` picks from model size vs. free VRAM.
- Kill-to-unload: if an entry cannot be freed (third-party code holding references), the worker reports it
  and the engine restarts the worker between jobs when VRAM is needed.

### 5.5 SDXL loading (single file, diffusers components)

- **Detection happens in Rust** from the safetensors header (no weights read): SDXL UNet keys under
  `model.diffusion_model.` with `label_emb` shaped for 2816 ADM inputs; prediction type from the marker keys
  real checkpoints carry: `v_pred` → v-prediction, `v_pred` + `ztsnr` → v-prediction with zero-terminal SNR,
  `edm_vpred.sigma_max` → EDM v-prediction (declared, mapped to the continuous-EDM denoiser). Components
  present: `conditioner.embedders.0/1` (CLIP-L / CLIP-G), `first_stage_model` (VAE). The loader node also has
  an explicit `prediction: auto|eps|v|v_ztsnr` override for mislabelled files.
- **Loading**: Python opens the file with `safetensors.safe_open` and splits it by prefix into UNet, CLIP-L,
  CLIP-G and VAE state dicts; each component is built from a local diffusers/transformers config shipped
  in `plugins/core/configs/` (`UNet2DConditionModel.from_single_file(sd, config=…)`, `AutoencoderKL` likewise;
  `CLIPTextModel` and `CLIPTextModelWithProjection` via `from_config` + the key conversion), with
  `low_cpu_mem_usage` so nothing is materialised twice. Missing components are not an error at load:
  a UNet-only file yields `clip`/`vae` outputs that carry `missing`, and the UI shows a Warn badge on those
  sockets ("this file has no text encoders — connect a separate one").
- **Unsupported files** are classified, not mis-loaded: community folders contain DiT checkpoints whose
  keys use `model.diffusion_model.blocks.N.adaln_modulation…`; the registry marks them
  `Unsupported { family_guess }` and the model browser shows them dimmed with the reason.
- **VAE**: `AutoencoderKL` with the SDXL config; latent channels read from `decoder.conv_in.weight` shape
  (4 → SDXL family, 16 → FLUX). "Decoder-only" VAEs exist in two shapes in the wild: files that contain only
  `decoder.*` (+ `post_quant_conv`) and files with a fine-tuned decoder plus the stock encoder. The loader
  handles both: with no encoder keys the `Vae` value is marked `encode: false`, `VaeEncode` fails fast with
  "This VAE has no encoder; use the checkpoint's VAE for encoding", and the socket shows a decode-only
  marker. SDXL VAE runs in bf16 where supported (no fp16 overflow), else fp32; tiled encode/decode is a node
  option with overlap blending.
- **Clip skip**: `ClipSetLastLayer(stop_at: -1…-24)` sets which hidden state the encoders return (CLIP-L
  penultimate by default for SDXL as trained; `-2` is the common anime-model setting). The UI shows it as
  "Clip skip 2" with the underlying value in the tooltip.

### 5.6 Sampling library (`leaxer_core_nodes.sampling`)

Written for Leaxer from the papers and from k-diffusion (MIT) and UniPC (MIT) reference code; no ComfyUI
code is copied (GPL-3.0).

- **Denoiser wrappers** turn any backbone into `D(x, σ, cond) → x0`:
  - `DiscreteEps` / `DiscreteV` (SDXL): σ table from the scaled-linear β schedule (β 0.00085→0.012, 1000
    steps); `c_in = 1/√(σ²+1)`; t from σ by log-σ interpolation; eps: `x0 = x − σ·ε`; v: `x0 = x·1/(σ²+1) −
    v·σ/√(σ²+1)`.
  - `ztsnr`: the σ table is rescaled so the terminal ᾱ is (numerically) zero (Lin et al., "Common Diffusion
    Noise Schedules and Sample Steps are Flawed"); σ_max becomes very large (≈ 4.5e3), the first step
    samples from pure noise and `x0 ≈ −v` there. Sampler state stays in float32 throughout; the model runs in
    bf16/fp16.
  - `Flow` (FLUX): `x_σ = (1−σ)·x0 + σ·ε`, the transformer predicts velocity, `x0 = x − σ·v`; latents are packed
    2×2 into 64 channels with `img_ids`/`txt_ids` and normalised with the AE's scale/shift.
- **Schedulers** (σ lists): `normal` (uniform in timestep), `karras` (ρ = 7), `exponential`, `sgm_uniform`,
  `simple` (evenly strided through the σ table), `beta` (α = β = 0.6 quantiles over the table). For flow
  models the table is the shifted flow schedule `σ(t) = e^μ / (e^μ + (1/t − 1))` with μ either fixed (schnell:
  shift 1.0) or **resolution-dependent** (dev): μ linear in image token count from (256 tokens, 0.5) to (4096
  tokens, 1.15), the same rule as the reference pipeline. `base_shift`/`max_shift` are advanced inputs.
- **Samplers**: `euler`, `euler_ancestral`, `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_sde`, `dpmpp_3m_sde`, `ddim`
  (deterministic DDIM is Euler on the probability-flow ODE in σ-space; implemented as such and labelled
  DDIM), `uni_pc` (bh2 variant). For flow models the ancestral and SDE variants use the rectified-flow noise
  re-injection (re-noise with `(1−σ_next)·x0 + σ_next·ε` split into deterministic and stochastic parts);
  FLUX exposes `euler`, `euler_ancestral`, `dpmpp_2m`, `uni_pc` via `by_arch`.
- **CFG**: `u + s·(c − u)` batched in one forward when VRAM allows; `cfg = 1` skips the unconditional pass.
  **CFG rescale** φ (Lin et al.) rescales the guided prediction to the standard deviation of the
  conditional one (per sample over C,H,W) and mixes by φ; recommended 0.7 for ztsnr models — the UI shows
  that hint on the sampler when the model attribute says `v_ztsnr`. FLUX dev uses distilled guidance from the
  conditioning (`guidance` embedded), so the sampler's `cfg` defaults to 1 for `flux1` models.
- **Noise and determinism**: initial noise and every ancestral/SDE noise draw come from a CPU
  `torch.Generator` seeded per batch item (`seed + i`), generated in float32 and moved to the device, so a
  seed composes the same on any GPU and any batch item can be reproduced alone. SDE samplers use a CPU
  Brownian-tree noise sampler seeded the same way.
- **Advanced sampler**: `add_noise`, `start_step`, `end_step`, `return_with_leftover_noise` slice the σ list;
  `denoise < 1` takes the tail of a longer schedule (img2img/hires). Two advanced samplers chain exactly.
- **Inpainting** (`Latent.noise_mask`): after every step the unmasked region is replaced by the original
  latent re-noised to the next σ (same code path for SDXL and FLUX); the mask is feathered in latent space.
- **Previews**: the step callback hands the current `x0` to `ctx.progress(preview=…)`.

### 5.7 Conditioning

- **Prompt syntax** (shared parser, also used by the UI to highlight weights): `(word)` ×1.1, `((word))`
  ×1.21, `(word:1.3)` explicit, `[word]` ÷1.1, `\(` / `\)` escapes, `BREAK` forces a new 75-token chunk.
  Text is tokenized into 75-token chunks (+BOS/EOS), each encoded separately and concatenated along the
  sequence (long prompts work). Weighting default: ComfyUI-compatible interpolation from the empty-prompt
  embedding (`z' = z₀ + w·(z − z₀)`), so prompts ported from ComfyUI behave the same; an advanced
  `weighting: comfy|a1111` input offers A1111's scale-and-renormalise.
- **SDXL encode**: both encoders (CLIP-L hidden 768 + CLIP-G hidden 1280 concatenated to 2048), pooled output
  from CLIP-G's projection, and the size/crop micro-conditioning `add_time_ids = (orig_h, orig_w, crop_top,
  crop_left, target_h, target_w)`. Size inputs default to `auto`: the sampler fills them from the latent
  size, so users never see wrong-size artefacts from forgotten widgets. Separate `text_l`/`text_g` is an
  advanced option.
- **Combine** (average of the denoised predictions of several conditionings, each with its own weight) and
  **Concat** (sequence concatenation) for both families; negative prompts are just the `negative` input.

### 5.8 FLUX.1 (dev and schnell)

- **Detection (Rust)**: `double_blocks.0.img_attn.qkv.weight` (with or without the `model.diffusion_model.`
  prefix) → `flux1`; `guidance_in.in_layer.weight` present → dev, absent → schnell. GGUF files are parsed by a
  small Rust GGUF header reader (metadata KV + tensor infos only), giving the same names plus per-tensor
  quant types (Q8_0, Q4_K_S, …). Precision attribute from tensor dtypes (BF16, F8_E4M3, F8_E5M2) or GGUF types.
- **Local configs, never gated downloads**: `configs/flux1-dev/transformer/config.json` (`guidance_embeds:
  true`) and `configs/flux1-schnell/…` (`false`): 19 double + 38 single blocks, 24 heads × 128, joint
  dim 4096, pooled 768, rope axes (16, 56, 56), `in_channels: 64`. The AE config: `latent_channels: 16`,
  `block_out_channels: [128, 256, 512, 512]`, `scaling_factor: 0.3611`, `shift_factor: 0.1159`,
  `use_quant_conv: false`, `use_post_quant_conv: false`. CLIP-L (ViT-L/14 text) and T5 v1.1 XXL encoder
  configs; CLIP BPE vocab/merges and the T5 SentencePiece model ship in `assets/` with their licenses.
  diffusers' `from_single_file(..., config=<local dir>)` accepts a local directory, so nothing touches the
  network.
- **Transformer weights**:
  - bf16 safetensors: `FluxTransformer2DModel.from_single_file(sd, config=…, torch_dtype=bf16)`.
  - fp8 e4m3fn / e5m2 safetensors: weights stay fp8 in memory (≈ 12 GB instead of 24 GB). Load the converted
    state dict into an empty-weights model keeping Linear weights in their file dtype and everything else
    in bf16, then `apply_layerwise_casting(storage_dtype=fp8, compute_dtype=bf16)` (diffusers hook; norms and
    embeddings skipped by the model's own skip patterns). Files carrying per-tensor scale keys ("scaled fp8")
    multiply by the scale during the cast.
  - GGUF (Q8_0, Q4_K_S, …): `from_single_file(path, quantization_config=GGUFQuantizationConfig(
    compute_dtype=bf16), config=…)`; weights stay quantised and dequantise per layer at matmul time.
  - On-the-fly NF4: bitsandbytes `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=bf16)` from a bf16 or fp8 source; offered when bitsandbytes is importable on the
    platform, otherwise the option is disabled with the reason.
- **Text encoders** (`FluxTextEncoderLoader`): CLIP-L from a single safetensors (key-mapped into
  `CLIPTextModel`), T5-XXL encoder from fp16 or fp8 safetensors (fp8 kept as storage dtype with layerwise
  casting) or from GGUF (linear layers replaced by diffusers' GGUF linear with `GGUFParameter` weights so
  Q8_0 stays ≈ 5 GB; transformers' own GGUF path dequantises at load and is used only as a fallback). Device
  `auto|gpu|cpu`: with "encoders on CPU" T5 runs in bf16 on the CPU (slow but VRAM-free) and its output is
  cached by prompt, so re-runs with an unchanged prompt never touch T5 again.
- **FluxTextEncode**: T5 text (max 512 tokens for dev, 256 for schnell), CLIP-L pooled from the same text or
  an optional separate `clip_text`, `guidance` (default 3.5; ignored for schnell and greyed out when the
  connected model is schnell). Output `Conditioning<flux1>`.
- **Sampling**: the shared sampler with the `Flow` denoiser; defaults when a flux1 model is connected:
  dev → euler/simple, 20–28 steps, cfg 1; schnell → euler/simple, 4 steps. img2img via `VaeEncode` + denoise;
  masked inpaint via `SetLatentNoiseMask`.
- **Memory modes for 8–16 GB cards** (loader inputs, `auto` default): `gpu`; `model_offload` (transformer
  and encoders alternate on the GPU; one swap per job thanks to prompt caching); `sequential` (group
  offloading with streams; slowest, fits Q4 on 8 GB); encoders on CPU. `auto` chooses from model bytes vs. free
  VRAM and states the choice in the node's run info ("Model offload — 11.8 GB model, 10.1 GB free").
- **LoRA formats** for FLUX: kohya (`lora_unet_double_blocks_…`), XLabs (`double_blocks.N.processor.…`),
  diffusers/ai-toolkit (`transformer.…lora_A/B`); see 5.9.
- **Mixed graphs**: a FLUX base pass → `VaeDecode` → `Image` → SDXL `VaeEncode` → SDXL detail sampler works as
  ordinary typed graph; the scheduler orders the swaps (4.3).

### 5.9 LoRA, LoCon, LoHa (one adapter engine for both families)

1. **Detect format** from keys: kohya/LyCORIS (`lora_unet_*`, `lora_te1_*`, `lora_te2_*`), diffusers/PEFT
   (`…lora_A.weight`), XLabs FLUX; adapter kind per module from suffixes: `lora_down/up` (+`alpha`) = LoRA,
   conv weights with 4-D `lora_down` = LoCon, `lora_mid` = LoCon with Tucker core, `hada_w1_a…` = LoHa,
   `lokr_w1…` = LoKr, `dora_scale` = DoRA.
2. **Map module names** to the diffusers module paths of the loaded model. SDXL kohya names follow the
   original LDM layout (`input_blocks_4_1_transformer_blocks_0_attn1_to_q`); FLUX kohya names follow the BFL
   layout with fused `qkv`. The mapping reuses diffusers' published conversion helpers
   (`_maybe_map_sgm_blocks_to_diffusers` / `_convert_unet_lora_key` for SDXL, `_convert_kohya_flux_lora_to_diffusers`
   and `_convert_xlabs_flux_lora_to_diffusers` for FLUX) applied to *names only*; the helpers are private API,
   so the diffusers version is pinned in the lock and a fallback table derived from the checkpoint
   conversion covers anything they miss. Fused-qkv deltas are split into `to_q/to_k/to_v` by rows. Text-encoder
   keys map to transformers CLIP module names.
3. **Compute ΔW** per adapter kind: LoRA `(α/r)·up@down` (conv via reshape; Tucker via the mid core), LoHa
   `(α/r)·(w1a@w1b)⊙(w2a@w2b)`, LoKr Kronecker product, DoRA magnitude rescale.
4. **Apply** with separate model and CLIP strengths, stackable: dense bf16/fp16 weights are patched in place
   with an fp32 backup of each touched weight kept on CPU (patch/unpatch is cheap; changing a strength
   re-patches only that LoRA's modules); fp8, GGUF and NF4 weights are never re-quantised — LoRA runs as a
   low-rank side path in the forward (`y += s·(x@downᵀ)@upᵀ`, or a cached dense ΔW in compute dtype when
   memory allows). The model manager's variant key includes the patch set, so switching between two LoRA
   stacks on the same base does not reload the base.
5. **Report** unmatched keys as a node warning with counts ("812 matched, 0 unmatched"), so a LoRA for the
   wrong family is obvious; the registry already prevents most such links by type (`Lora` files carry a target
   architecture attribute from metadata `ss_base_model_version` or key shapes).

### 5.10 Core node pack — every node in R§7

Notation: `A` is an architecture variable bound by unification. "W:" lists widget kinds. All nodes are
`core@1.0/…`. Python unless marked **Rust**.

**Loaders**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| CheckpointLoader | `ckpt: Model file` (W: model picker, kinds checkpoint), `prediction` (auto/eps/v/v_ztsnr, advanced) | `model: Model<Of(ckpt)>`, `clip: Clip<…>`, `vae: Vae<…>` | Single-file SDXL; eps vs v-pred/ztsnr from header; UNet-only files mark missing components |
| DiffusionModelLoader | `file` (W: model picker, kinds diffusion model) | `model: Model<Of(file)>` | UNet-only SDXL files |
| VaeLoader | `vae` (W: model picker) | `vae: Vae<Of(vae)>` | SDXL (4-ch) and FLUX AE (16-ch); decoder-only aware |
| LoraLoader | `model: Model<A>`, `clip: Clip<A>` (optional), `lora` (W: model picker filtered to A), `strength_model`, `strength_clip` (W: slider −2..2) | `model`, `clip` | kohya + LyCORIS LoCon/LoHa/LoKr, SDXL and FLUX formats; chain to stack |
| LoraStack | `model`, `clip`, variadic `lora_i` + `strength_i` rows | `model`, `clip` | Convenience: one node, many LoRAs, toggle per row |
| ClipSetLastLayer | `clip: Clip<A>`, `stop_at` (−1…−24, W: number shown as "Clip skip") | `clip` | |
| UpscaleModelLoader | `model` (W: model picker, kinds upscale) | `Opaque<core.upscale_model>` | spandrel; `.pth` loaded weights-only and flagged as pickle format |
| DetectorLoader | `model` (W: picker, kinds detector bbox/segm) | `Opaque<core.detector>` | ultralytics |
| SamLoader | `model` (W: picker, kinds sam), `device` | `Opaque<core.sam>` | SAM ViT-B/L/H |
| FluxTransformerLoader | `file` (safetensors bf16/fp8 or GGUF), `variant` (auto/dev/schnell), `weights` (auto/bf16/fp8_e4m3fn/fp8_e5m2/nf4), `memory_mode` | `model: Model<flux1>` | 5.8 |
| FluxTextEncoderLoader | `clip_l`, `t5` (fp16/fp8/GGUF), `device` (auto/gpu/cpu) | `clip: Clip<flux1>` | |

**Conditioning**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| TextEncode | `clip: Clip<A>`, `text` (W: prompt), `width/height/crop_w/crop_h/target_w/target_h` (auto, advanced; SDXL only), `weighting` (advanced) | `Conditioning<A>` | Dispatches by arch; for `flux1` behaves like FluxTextEncode with defaults |
| FluxTextEncode | `clip: Clip<flux1>`, `text` (prompt), `clip_text` (optional), `guidance` (number, default 3.5) | `Conditioning<flux1>` | |
| FluxGuidance | `cond: Conditioning<flux1>`, `guidance` | `cond` | Change guidance without re-encoding |
| ConditioningCombine | variadic `in_i: Conditioning<A>` + weights | `Conditioning<A>` | Prediction averaging |
| ConditioningConcat | `to`, `from` | `Conditioning<A>` | Sequence concat |

**Latent**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| EmptyLatent | `preset` (W: select: SDXL/FLUX buckets 1024², 896×1152, 832×1216, 768×1344, landscape mirrors, custom), `width`, `height`, `batch` | `Latent<A>` | One node for both families: channels and packing come from the bound `A` |
| LatentUpscale | `latent`, `mode` (to size / by factor), `width/height/scale`, `method` (nearest/bilinear/bicubic/area) | `latent` | |
| VaeEncode | `vae: Vae<A>`, `image`, `tiled` (toggle), `tile_size`, `overlap` (advanced) | `Latent<A>` | Fails fast on decoder-only VAE |
| VaeDecode | `vae`, `latent`, `tiled`, `tile_size`, `overlap` | `Image` | Auto-suggests tiled on OOM |
| SetLatentNoiseMask | `latent`, `mask` | `latent` | Inpaint for both families |
| LatentBatch / LatentFromBatch | two latents / `index`, `length` | `latent` | Batch is a tensor dimension |

**Sampling**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| Sampler | `model, positive, negative, latent, seed, steps, cfg, sampler, scheduler, denoise, cfg_rescale`, flow `base_shift/max_shift` (advanced) | `latent` | Samplers and schedulers filtered by arch; live preview |
| SamplerAdvanced | Sampler inputs + `add_noise, start_step, end_step, return_with_leftover_noise, noise_seed` | `latent` | |

**Image**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| LoadImage | `file` (W: image picker with thumbnail; drag-drop target) | `image`, `mask` (from alpha) | Reads Leaxer PNGs' manifest into the inspector |
| SaveImage | `image`, `prefix`, `format` (png) | `File<image/png>` | Embeds manifest + graph; output node |
| PreviewImage | `image` | — | Viewer-only (temp files, cleaned on exit); output node |
| ImageScale | `image`, `mode` (to size / by factor / longest side), `width/height/scale`, `fit` (stretch/crop/pad), `filter` (lanczos/bicubic/bilinear/nearest/area) | `image` | |
| UpscaleWithModel | `upscale_model`, `image`, `tile` (auto) | `image` | spandrel; auto tiling on OOM |
| ImageCrop | `image`, `x, y, width, height` | `image` | |
| ImageComposite | `base`, `overlay`, `x, y`, `mask` (optional), `blend` (normal/multiply/screen/overlay/soft light/add/difference), `opacity` | `image` | |
| ApplyLut | `image`, `lut` (W: file picker, `.cube` in LUT folders), `strength` | `image` | 1D/3D cube, trilinear (tetrahedral option) |
| ColorAdjust | `image`, `brightness, contrast, saturation, gamma, temperature, tint`, `curve` (W: curve) | `image` | |
| ImageToMask / MaskToImage | channel select | `mask` / `image` | Explicit conversions |
| PaintMask | `image`, `strokes` (W: mask painter over `image`) | `mask` | The mask painter widget's host node |
| SolidColor | `color` (W: color), `width, height` | `image` | Uses the color widget |

**Masks and detailing**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| Detect | `detector`, `image`, `threshold`, `max_detections`, `labels` (text filter), `dilation` | `segs: Opaque<core.segs>`, `mask` (union) | bbox and segm models; `segs` = list of {bbox, mask, confidence, label} |
| SamSegment | `sam`, `image`, `segs` (prompts from boxes), `threshold` | `segs`, `mask` | Refines boxes into masks |
| SegsFilter | `segs`, `by` (label/size/confidence), `keep` (largest N / all) | `segs` | |
| SegsToList | `segs` | `List<Opaque<core.seg>>` | Feeds Map for per-face detailing |
| MaskGrow | `mask`, `pixels` (±) | `mask` | |
| MaskFeather | `mask`, `radius` | `mask` | |
| CropToMask | `image`, `mask` or `seg`, `padding`, `target_size` (e.g. 1024), `snap` (8/64) | `image`, `mask`, `crop: Opaque<core.crop>` | Upscales the crop to the model's sweet spot |
| StitchBack | `base`, `patch`, `crop`, `mask`, `feather` | `image` | Downscale + feathered paste |
| FaceDetailer | `image, model, clip?, vae, positive, negative, detector, sam?, seed, steps, cfg, sampler, scheduler, denoise, padding, target_size, feather` | `image`, `mask` | **Subgraph node** shipped in `subgraphs/`: Detect → SegsToList → Map(CropToMask → VaeEncode → SetLatentNoiseMask → Sampler → VaeDecode) → fold StitchBack. "Open subgraph" shows its inside |

**Tiled upscale**

| Node | Inputs | Outputs | Notes |
| --- | --- | --- | --- |
| TiledUpscale | `image, model, positive, negative, vae, upscale_model?, scale_by, tile_width, tile_height, padding, mask_blur, seed, steps, cfg, sampler, scheduler, denoise, seam_fix` (none/band/half-tile/half-tile+intersections), `seam_fix_denoise, seam_fix_width` | `image` | Upscale (model or lanczos) → tiled img2img with padded context and feathered tile masks → seam-fix pass; progress per tile; one deterministic seed per tile |

**Rust primitives and control** (in-process; graphs of these never start Python)

| Node | Ports | Notes |
| --- | --- | --- |
| Int / Float / String / Bool | `value` → `value` | Constant sources (any input can also hold a constant directly) |
| Seed | `seed` (W: seed: fixed/random/increment + dice) → `Seed` | Shared seed for several samplers |
| Template | `template` ("{subject} at {place}") + variadic named inputs → `String` | Named slots appear as rows as you type |
| Concat | variadic `String`, `separator` → `String` | |
| Wildcard | `text` with `__bank__` and `{a\|b\|c}`, `seed`, bank folder → `String` | Banks are multi-line text files from configured folders; nested; seeded; folded at compile and recorded |
| RandomChoice | `bank: String (multi-line) or List<String>`, `seed`, `count` → `String` / `List<String>` | |
| Switch | `index: Int`, variadic `in_i: $T` → `$T` | Moves handles, not data |
| Select | `condition: Bool`, `if_true: $T`, `if_false: $T` (lazy) → `$T` | Eager-typed sibling of If |
| Math | `expr` ("a*b+1"), `a, b, c: Float` → `Float`, `Int` | Small safe expression language |
| Compare | `a, b`, `op` → `Bool` | |
| ListMake / ListIndex / ListLength | variadic `$T` → `List<$T>` / `list, index` → `$T` / `list` → `Int` | |
| Map | `list: List<$T>`, `body` (subgraph) → `List<$U>` | Per-item caching |
| If | `condition`, `then: $T` (lazy), `else: $T` (lazy) → `$T` | Only the chosen branch runs |
| Loop | `count`, `init: $S`, `body` → `$S` | |
| Retry | `body` (→ `value: $T`, `accept: Bool`), `max_attempts`, `seed` → `value`, `attempts`, `gave_up` | QA-gate loops |

**Templates** shipped in `plugins/core/templates/` and offered on the start screen: SDXL text-to-image,
SDXL v-pred (ztsnr, CFG rescale 0.7), SDXL hires fix (sampler → latent upscale → sampler at 0.5 denoise),
SDXL + LoRA stack, face detailer pass, tiled upscale, FLUX dev text-to-image (fp8 or GGUF), FLUX schnell
4-step, FLUX base → SDXL detail pass, wildcard batch with a retry gate.

---

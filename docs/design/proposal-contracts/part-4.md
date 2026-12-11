<!-- proposal-contracts, part 4 of 5; continued from part-3.md -->

## 12. Model registry and Python environments

### 12.1 Model roots and configuration

Configuration layers (each overrides the one before): built-in defaults → user config (`<config dir>/leaxer/config.toml`)
→ `.leaxer-dev/config.toml` in the working directory (development only, gitignored) → environment
variables (`LEAXER_MODEL_DIRS`, OS path-list separated; `LEAXER_DATA_DIR`; `LEAXER_OUTPUT_DIR`;
`LEAXER_UV`). Example `.leaxer-dev/config.toml`:

```toml
[[models.roots]]
path = "<models-dir>"          # a ComfyUI-style tree
layout = "comfy"               # comfy | flat
read_only = true

[[models.roots]]
path = "<flux-models-dir>"
layout = "flat"
read_only = true

[outputs]
dir = ".leaxer-dev/outputs"
```

`layout = "comfy"` maps folders to kind hints: `checkpoints → checkpoint`, `diffusion_models | unet →
diffusion_model`, `vae → vae`, `loras → lora`, `text_encoders | clip → text_encoder`, `upscale_models →
upscale`, `sams → sam`, `ultralytics/bbox → detector.bbox`, `ultralytics/segm → detector.segm`,
`luts → lut`. Model roots are never written to.

### 12.2 Index and hashing

- Index entry: `{ path, size, mtime_ns, sha256?, kind, arch?, format, detail }`, persisted in
  `<data dir>/models-index.json`; hashes cached by `(path, size, mtime)` so large files are hashed once.
- Hashing (SHA-256, interoperable with Hugging Face/community hashes) runs on a background thread with
  progress in the model browser; a run that needs a not-yet-hashed file hashes it first (shown as a
  node activity `hash`).
- `notify` watches roots; changes update the index and emit `ModelsChanged`.

### 12.3 Detection without loading weights

Safetensors: read the 8-byte little-endian header length and the JSON header only. GGUF: parse the
header (magic, version, metadata KV, tensor infos) without reading tensor data.

| detected | rule (key names; prefixes `model.diffusion_model.` optional) |
|---|---|
| SDXL checkpoint | `conditioner.embedders.1.model.transformer.resblocks.*` and `model.diffusion_model.label_emb.*` |
| v-prediction | key `v_pred` present; **zero-terminal-SNR** if `ztsnr` is also present (marker tensors used by v-pred SDXL community checkpoints; same convention ComfyUI reads [src]) |
| EDM v-pred | `edm_vpred.sigma_max` (recorded; not a prototype target) |
| FLUX.1 transformer | `double_blocks.0.img_attn.qkv.weight`; **dev** if `guidance_in.in_layer.weight` exists, else **schnell** (diffusers uses the same rule [src]); fill/depth by `img_in.weight` input width |
| weight dtype | header dtypes `F8_E4M3` / `F8_E5M2` / `BF16` / `F16`; GGUF tensor types (Q8_0, Q4_K, …) |
| VAE (SD-family, 4 ch) | `decoder.conv_in.weight` shape `[512, 4, 3, 3]`; **decoder-only** when no `encoder.*` keys |
| FLUX autoencoder (16 ch) | `decoder.conv_in.weight` shape `[512, 16, 3, 3]` |
| CLIP-L text encoder | `text_model.encoder.layers.*`, hidden 768 |
| T5-XXL encoder | `encoder.block.0.layer.0.SelfAttention.q.weight` (safetensors) or GGUF arch `t5`/`t5encoder` |
| LoRA (kohya/LoCon) | `lora_unet_*` / `lora_te{1,2}_*` with `.lora_down.weight`; LoCon when conv modules (4-D down weights) present; LoHa `hada_w1_a`; LoKr `lokr_w1` |
| FLUX LoRA | kohya `lora_unet_double_blocks_*`; XLabs `double_blocks.N.processor.*_lora*`; diffusers/ai-toolkit `transformer.transformer_blocks.N.attn.to_q.lora_A.weight` |
| pickled files (`.pt/.pth/.ckpt`) | not parsed; kind from folder; flagged `unsafe_format` (load needs approval unless loadable with `torch.load(weights_only=True)`) |

### 12.4 Environments (uv)

- uv binary: `LEAXER_UV` → bundled next to the executable (product) → `uv` on PATH (development).
- Python: `UV_PYTHON_INSTALL_DIR=<data>/py`, `UV_PYTHON_PREFERENCE=only-managed`, `uv python install 3.13`;
  system Python is never used.
- Short paths: `<data>/e/<8 hex>/` for environments, `<data>/uvc` for `UV_CACHE_DIR` (MAX_PATH, §15).
- **Grouping**: plugins whose `environment.group` matches are candidates to share one environment. The
  app writes `<env>/pyproject.toml` whose dependencies are the union of the group's pinned requirements
  (each plugin's lockfile exported to exact pins) plus the SDK, with the PyTorch CUDA index configured
  as an explicit uv index for `torch*` packages; runs `uv lock` then `uv sync --frozen`. If resolution
  fails, the conflicting plugin gets its own environment (reported in the UI). Env key = blake3 of the
  generated lock. One worker per environment.
- Plugins are loaded by path (`sys.path` insertion of `<plugin>/src`), so editing a plugin does not
  touch the environment; only dependency changes trigger a sync.
- Updates stop the environment's worker first (Windows file locks on `.pyd`/DLLs), then sync, under an
  environment lock file. A sync is an approval-gated action when it would download packages.
- Development: the core pack's pins live in `python/plugins/leaxer-core/pyproject.toml`; the dev flow is
  `leaxer env sync leaxer.core`.


---

## 13. Python worker internals and the core node pack

### 13.1 Worker process structure (`leaxer.worker`)

```
leaxer/worker/__main__.py    fd redirection (§7.1), Hello, Init, plugin import, main loop
leaxer/worker/io.py          framing, reader thread, writer lock
leaxer/worker/loop.py        executor: Execute → resolve inputs → call node → Result/Failed/Cancelled
leaxer/worker/values.py      ValueStore (id → object), descriptor rematerialisation, Release
leaxer/worker/transfer.py    shm/chunk/file export & import, tensor bundles, opaque registry
leaxer/worker/models.py      ModelManager (§8.4), memory-mode policy, ModelState reporting
leaxer/worker/devices.py     device selection, dtype policy (bf16 where supported), SDPA, TF32 on
leaxer/worker/preview.py     latent→RGB per arch, throttling, RGBA8 encoding
leaxer/sdk/*.py              decorators, declarations → manifest, check, run-node fake host
leaxer/_protocol.py          generated
```

Node calls run on the executor thread under `torch.inference_mode()`. Exceptions map to `ErrorKind`
(`torch.cuda.OutOfMemoryError` → `OutOfMemory` after emptying the cache; `lx.Cancelled` → `Cancelled`;
`lx.UserError` → `InvalidInput`; ImportError → `Dependency`) with the traceback in `detail`.

### 13.2 Component loading (no pipelines, no network)

Shared loader utilities in `leaxer_core/loading/`:

- `open_state_dict(path)` — safetensors `safe_open` (memory-mapped), or GGUF via the `gguf` reader.
- **Load each file once and split by prefix.** For an SDXL single-file checkpoint:
  `model.diffusion_model.*` → UNet, `first_stage_model.*` → VAE, `conditioner.embedders.0.transformer.*` →
  CLIP-L (already Hugging Face names), `conditioner.embedders.1.model.*` → OpenCLIP bigG.
- Convert names with diffusers' single-file converters (`convert_ldm_unet_checkpoint`,
  `convert_ldm_vae_checkpoint`, `convert_open_clip_checkpoint`, `convert_flux_transformer_checkpoint_to_diffusers`
  — all present in diffusers 0.43.0 `loaders/single_file_utils.py` [src]).
- Build modules from **vendored configs** (`leaxer_core/configs/{sdxl,flux1-dev,flux1-schnell,flux-ae,
  clip-l,t5-xxl}/config.json` + tokenizer files) with `from_config()` under meta-device init, then
  `load_state_dict(assign=True)` so per-tensor dtypes from the file are kept (essential for fp8).
  We do not call `from_single_file()` for SDXL because it re-reads the whole file per component and,
  without a local `config=`, fetches configs from the Hub (gated for FLUX) [src]. For GGUF transformers
  we do call `FluxTransformer2DModel.from_single_file(path, config=<vendored dir>, subfolder="transformer",
  quantization_config=GGUFQuantizationConfig(compute_dtype=bf16))`, which is the supported path for
  diffusers' GGUF linear layers [src].
- dev and schnell configs differ by `guidance_embeds` (true/false) [src: BFL reference configs]; both
  use 19 double + 38 single blocks, `joint_attention_dim 4096`, `pooled_projection_dim 768`.
- Latent conventions stored with the arch: SDXL VAE scale 0.13025 [mem]; FLUX AE `scale 0.3611`,
  `shift 0.1159`, 16 channels [src: BFL `flux/util.py`]. `LatentValue.samples` is always in model space
  (`(z - shift) * scale`); VAE nodes own the conversion.
- SDXL VAE numerics: decode in bf16 where supported, else fp32 (the original SDXL VAE overflows in fp16).

### 13.3 Model descriptors

```json
{ "loader": "leaxer_core.loaders.sdxl:unet",
  "file": { "sha256": "…", "path": "<resolved by host>" },
  "dtype": "fp16", "memory_mode": "auto",
  "sampling": { "kind": "discrete", "prediction": "v", "ztsnr": true },
  "patches": [ { "kind": "lora", "file": { "sha256": "…" }, "strength": 0.8, "targets": "unet" } ] }
```

Keys: `base key = blake3(loader, file hash, dtype, quantisation)` for the weights; `patched key = base
key + patches + strengths`. The model manager keeps base weights resident and applies/removes patch
sets (§13.5), so switching LoRA strength never reloads the base.

### 13.4 Sampling core (`leaxer_core/sampling/`)

- **Model sampling objects** (k-diffusion denoiser style):
  - `DiscreteEps/DiscreteV`: sigma table from `scaled_linear` betas (0.00085 → 0.012, 1000 steps);
    `c_in = 1/√(σ²+1)`; eps: `x0 = x − σ·ε`; v: `x0 = x/(σ²+1) − σ·v/√(σ²+1)`; timestep from σ by log-σ
    interpolation over the table.
  - **Zero-terminal-SNR**: rescale `√ᾱ` so the final step has SNR 0 (Lin et al. 2023), clamping the final
    ᾱ to a tiny ε so σ_max stays finite (≈ 4.5e3); only for v-prediction models flagged `ztsnr`.
  - `Flow` (FLUX): `x_σ = (1−σ)·x0 + σ·ε`, model predicts velocity, `x0 = x − σ·v`; σ ∈ (0,1]. The
    diffusers FLUX transformer takes `timestep = σ` and multiplies by 1000 internally, as it does for
    `guidance` (pass the raw guidance value) [src]. Latents are packed 2×2 into tokens with image ids;
    text ids are zeros [src: FluxPipeline].
  - **Timestep shift (FLUX)**: `σ(t) = e^μ / (e^μ + (1/t − 1))` with `μ = lerp over image tokens: 0.5 at
    256 → 1.15 at 4096` (tokens = h·w/(16·16) in pixels) for dev; schnell uses no shift — matches the BFL
    reference (`shift=(name != "flux-schnell")`) [src]. `SetFlowShift` overrides base/max shift or fixes μ.
- **Schedulers** produce σ sequences from the model's σ table: `normal` (uniform in timestep),
  `sgm_uniform` (uniform over n+1 then drop last), `simple` (strided table), `karras` (ρ = 7),
  `exponential` (log-uniform), `beta` (`scipy.stats.beta.ppf`, α = β = 0.6, mapped to timesteps); all
  append 0. `denoise < 1`: build `round(steps/denoise)` steps and keep the last `steps`.
- **Samplers** (ported from k-diffusion, MIT, with attribution): `euler`, `euler_ancestral` (rectified-flow
  re-noising variant for `Flow`), `dpmpp_2m`, `dpmpp_2m_sde`, `dpmpp_sde`, `dpmpp_3m_sde`, `ddim`
  (deterministic first-order step — the same update as Euler in σ-space for ε-models, kept as a named
  choice), `uni_pc` (UniPC-bh2, from the paper/official MIT code). All share the signature
  `sample(denoise_fn, x, sigmas, *, noise: NoiseSource, callback, **opts)`.
- **Noise**: initial noise `ctx.noise(seed, shape)` — CPU `torch.Generator`, float32, batch drawn in order
  from one generator (BFL's reference also draws on CPU [src]); ancestral noise from a second CPU
  generator seeded `seed+1`; SDE samplers use a `torchsde` Brownian tree on CPU seeded from the seed.
- **CFG**: `u + s·(c − u)`, batched cond/uncond in one forward when memory allows; `cfg == 1` or no
  negative → single pass (FLUX dev). **CFG rescale** (Lin et al. 2023): rescale the guided prediction to
  the conditional prediction's std, blend by φ, computed in the model's native prediction space.
- **Conditioning entries**: multiple entries (`ConditioningCombine`) are evaluated separately and
  averaged with their strengths (and masks/areas when set).
- **Inpaint**: with `noise_mask`, after each step `x = m·x + (1−m)·noised(original, σ_next)` (flow:
  `(1−σ)·x0 + σ·ε`).
- **Advanced**: `start_step`/`end_step` slice the σ sequence; `add_noise=false` skips initial noise;
  `return_leftover_noise` returns the latent at `σ_end` instead of denoising to 0.
- Previews: `ctx.step_callback(total, arch)` converts the current x0 estimate with the arch's linear
  latent→RGB matrix (4×3 for SDXL, 16×3 for FLUX, plus bias). The pack ships these matrices, fitted by
  `leaxer_core/tools/fit_preview.py` (least squares between latents and their VAE decodes).

### 13.5 Text encoding, prompt weighting, LoRA

- **Prompt syntax** (`conditioning/prompt.py`): `(text)` ×1.1, `(text:w)` ×w, `[text]` ÷1.1, nesting
  multiplies, `\(` `\)` `\[` `\]` escape, `BREAK` (upper case, whitespace-separated) forces a new chunk.
  Tokens are packed into 75-token chunks (+BOS/EOS = 77) per encoder; chunks encode separately and
  concatenate along the sequence; pooled output comes from the first chunk.
- **Weighting modes** (`weighting` input): `comfy` (default) — `z_w = z_empty + (z − z_empty)·w` per token;
  `a1111` — `z·w` then rescale to the unweighted mean.
- **SDXL**: CLIP-L and bigG hidden states at the configured layer (default penultimate; `ClipSetLastLayer`
  −1 = last, −2 = penultimate — the common "clip skip 2" setting equals the SDXL default), concatenated
  to 2048; pooled = bigG projected EOS; `time_ids = [orig_h, orig_w, crop_top, crop_left, target_h, target_w]`.
- **FLUX**: CLIP-L pooled (77 tokens) + T5-XXL sequence (512 tokens dev, 256 schnell [src: BFL cli]);
  `guidance` stored in the conditioning entry (dev only). Weight syntax applies to the CLIP part; T5 is
  given the prompt with weight markup stripped.
- **LoRA engine** (`loras/`):
  - Key mapping: SDXL kohya keys use LDM module paths (`lora_unet_input_blocks_4_1_…`). The loader
    builds an exact LDM→diffusers module map by running the diffusers UNet converter over the
    checkpoint's own key list with sentinel values and reading back where each key went; text encoder
    keys `lora_te1_*`/`lora_te2_*` map to Hugging Face CLIP module names directly. FLUX: kohya (fused
    `qkv` → split the up-matrix into q/k/v rows), XLabs and diffusers/ai-toolkit formats via diffusers'
    converters (`_convert_kohya_flux_lora_to_diffusers`, `_convert_xlabs_flux_lora_to_diffusers` [src];
    private API — pinned diffusers version) plus our adapter math.
  - Adapters: LoRA (`up @ down · α/r`), **LoCon** (conv down `[r, in, k, k]` + up `[out, r, 1, 1]`, optional
    Tucker `lora_mid`), **LoHa** (`(w1a@w1b) ⊙ (w2a@w2b) · α/r`, optional `t1/t2`), LoKr (Kronecker),
    DoRA magnitude (`dora_scale`) when present.
  - Application: for fp16/bf16 base weights, deltas are **merged in place** with the originals backed up
    on CPU (unmerge = restore); for fp8/GGUF/NF4 base weights, adapters run as a **side path** in a
    forward hook (`y = Wx + s·B(Ax)`, conv analog), so quantised weights are never dequantised for
    merging. Separate model/clip strengths; any number of LoRAs stack (descriptor patch list order).

### 13.6 FLUX specifics (`leaxer_core/flux/`)

- **Transformer weights**:
  - bf16 safetensors: meta init + `assign`.
  - fp8 (e4m3fn, e5m2): load with original dtypes kept; apply diffusers `apply_layerwise_casting`
    (storage fp8, compute bf16, norms/embeddings skipped) [src]. Memory ≈ 12 GB instead of 24 GB.
  - GGUF (Q8_0, Q4_K_S, Q5_K, Q6_K, …): diffusers GGUF quantiser (`GGUFLinear` with on-the-fly
    dequantisation; supported types include Q4_K, Q5_K, Q6_K, Q8_0 [src]).
  - NF4 (option `quantize: nf4`): quantise `nn.Linear` weights at load into bitsandbytes 4-bit layers
    (compute bf16). Primary path `BitsAndBytesConfig(load_in_4bit, nf4)` via the quantizer hook; if that
    rejects an fp8 source, dequantise per layer to bf16 then quantise (our own replace loop).
- **Text encoders**: CLIP-L fp16; T5-XXL fp16, fp8 (layerwise casting) or GGUF. transformers can read a
  T5 GGUF but dequantises everything at load [src], so for GGUF T5 we build `T5EncoderModel` from the
  vendored config and swap its `nn.Linear` layers for the same GGUF linear used for the transformer,
  keeping weights quantised. `device: auto | gpu | cpu` — `auto` puts T5 on CPU when VRAM is short;
  encoding results are cached, so a fixed prompt never re-encodes.
- **Memory modes** for 8–16 GB cards: `model_offload` (whole module moved on `use`), `sequential_offload`
  (diffusers `apply_group_offloading(block_level, num_blocks_per_group=1, use_stream=True)` [src]),
  encoders on CPU. Interaction of group offloading with GGUF parameters is unverified (§17).
- **img2img**: VAEEncode → Sampler(denoise < 1) — the σ sequence starts at the shifted σ for that denoise.
  **Masked inpaint**: SetLatentNoiseMask + the same per-step blending as §13.4.

### 13.7 Image, mask and detail implementations

- Resampling: Lanczos via Pillow per frame on CPU (exact Lanczos), bicubic/bilinear/area/nearest via
  `torch.nn.functional.interpolate` on device.
- `UpscaleWithModel`: spandrel `ModelLoader().load_from_file()` → `ImageModelDescriptor` (scale,
  size requirements, tiling hints) [src]; tiled inference with overlap and feathered blending; fp16
  when supported.
- `ApplyLUT`: `.cube` parser (`LUT_3D_SIZE`, `DOMAIN_MIN/MAX`, 1D LUTs), trilinear lookup via `grid_sample`
  on a 3-D texture, strength blend.
- `ColorAdjust`: exposure, brightness, contrast, saturation, gamma, hue, temperature/tint, and an
  optional RGB/master curve (Curve widget value = control points, evaluated as a monotone cubic).
- Detection (detect plugin): ultralytics `YOLO(path)`, boxes/scores/labels and segmentation masks;
  SAM: `segment_anything` `sam_model_registry[variant](checkpoint)` + `SamPredictor` box prompts [src].
- Crop-to-mask: bbox of the mask (+padding, square-ish expansion, clamped), resized so the long side is
  `target_side` (multiple of 8/16 per arch), returns the crop, its mask and a `leaxer.core.crop` opaque
  (source rect, scale, original size). Stitch: inverse resize, feathered mask, composite onto the base.
- Tiled upscale: grid of tiles over the upscaled image with `tile_padding` context; each tile is
  VAE-encoded, sampled at `denoise`, decoded and blended with a `mask_blur` feather; seam fix modes
  `none`, `band` (re-sample bands along seams), `half_tile` (offset grid), `half_tile_intersections`;
  progress counts tiles × steps; one node, one worker call (no per-tile graph overhead).


### 13.8 Node catalog (every R§7 node)

Type ids are `leaxer.std@1.0/…` (Rust primitives), `leaxer.flow@1.0/…` (Rust control flow),
`leaxer.core@1.0/…` (Python core pack), `leaxer.detect@1.0/…` (Python detect plugin). `A` is an arch
variable.

**Rust primitives and control flow**

| node | inputs | outputs | notes |
|---|---|---|---|
| std/Int, Float, String, Bool | `value` (const, widget per type) | `value` | pure, folded |
| std/Seed | `seed: Seed` (seed widget: fixed/random/increment + value) | `seed: Seed` | resolved by the compiler, recorded |
| std/StringTemplate | `template: String`, `values: String…` (variadic) | `text: String` | `{0}`, `{1}` or `{label}` placeholders |
| std/StringConcat | `parts: String…`, `separator` | `text` | |
| std/Wildcard | `text: String` (`{a\|b\|c}` alternatives, `__bank__` references), `seed: Seed` | `text: String` | banks = `.txt` files (one entry per line, `#` comments, multi-line entries separated by `---`) in configured wildcard folders; choice via ChaCha8 seeded from `(seed, node path, occurrence)`; recursive up to depth 8 |
| std/RandomChoice | `bank: String(multiline) \| File<text/plain>`, `seed`, `count: Int`, `unique: Bool` | `choice: String`, `choices: List<String>` | |
| std/Switch | `index: Int`, `values: T…` (variadic, lazy) | `value: T` | only the selected input is evaluated |
| std/Math | `op: add sub mul div pow min max mod abs floor ceil round`, `a: Float`, `b: Float` | `float: Float`, `int: Int` | |
| std/Compare | `op: eq ne lt le gt ge`, `a: T`, `b: T` | `result: Bool` | T ∈ Int, Float, String |
| std/MakeList | `items: T…` | `list: List<T>` | |
| std/ListIndex | `list: List<T>`, `index: Int` (negative from end) | `item: T` | |
| std/ListLength | `list: List<T>` | `length: Int` | |
| flow/Map, Loop, If, Retry | §4.4 | §4.4 | regions |

**Loaders (Python, core)**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/LoadCheckpoint | `ckpt: ModelFile<checkpoint>`, `prediction: auto\|eps\|v\|v_ztsnr`, `dtype: auto\|fp16\|bf16` | `model: Model<A>`, `clip: Clip<A>`, `vae: Vae<A>` | `A := arch(ckpt)` (SDXL in the prototype); `auto` uses the `v_pred/ztsnr` markers |
| core/LoadVAE | `vae: ModelFile<vae>`, `dtype: auto` | `vae: Vae<A>` | SD-family 4-ch (incl. decoder-only: `can_encode=false`, VAEEncode then errors clearly) and FLUX AE (16-ch) |
| core/LoadLoRA | `model: Model<A>`, `clip: Clip<A>` (optional), `lora: ModelFile<lora>`, `strength_model: Float`, `strength_clip: Float` | `model: Model<A>`, `clip: Clip<A>` | kohya, LoCon, LoHa, LoKr, FLUX kohya/XLabs/diffusers; chain to stack |
| core/LoadUpscaleModel | `file: ModelFile<upscale>` | `upscale_model: Opaque<leaxer.core.upscale_model>` | spandrel |
| core/ClipSetLastLayer | `clip: Clip<A>`, `last_layer: Int (−1…−24)` | `clip: Clip<A>` | descriptor change only |
| core/LoadDiffusionModel | `file: ModelFile<diffusion_model>`, `weight_dtype: auto\|bf16\|fp8_e4m3fn\|fp8_e5m2`, `quantize: none\|nf4`, `memory_mode: auto\|gpu\|model_offload\|sequential_offload` | `model: Model<A>` | FLUX.1 dev/schnell; safetensors or GGUF; `A := arch(file)` |
| core/LoadFluxTextEncoders | `clip_l: ModelFile<text_encoder>`, `t5: ModelFile<text_encoder>`, `t5_dtype: auto\|fp16\|fp8_e4m3fn`, `device: auto\|gpu\|cpu` | `clip: Clip<flux1>` | T5 may be GGUF |

**Conditioning**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/TextEncodeSDXL | `clip: Clip<sdxl>`, `text: String (prompt widget)`, `width, height, crop_w, crop_h, target_width, target_height: Int` (default 1024/0), `weighting: comfy\|a1111` | `conditioning: Conditioning<sdxl>` | both encoders, size/crop conditioning, weights, BREAK; negatives are a second encode wired to `negative` |
| core/TextEncodeFlux | `clip: Clip<flux1>`, `clip_text: String`, `t5_text: String` (empty = same as clip_text), `guidance: Float = 3.5` | `conditioning: Conditioning<flux1>` | distilled guidance as an input; ignored by schnell |
| core/FluxGuidance | `conditioning: Conditioning<flux1>`, `guidance: Float` | `conditioning` | |
| core/ConditioningCombine | `items: Conditioning<A>…` | `conditioning: Conditioning<A>` | entries averaged at sampling |
| core/ConditioningConcat | `to: Conditioning<A>`, `from: Conditioning<A>` | `conditioning` | token-axis concat |

**Latent**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/EmptyLatent | `arch: String (sdxl\|flux1)`, `preset: String` (SDXL/FLUX buckets, e.g. 1024×1024, 832×1216, 1216×832, 896×1152, 1344×768, custom), `width, height, batch: Int` | `latent: Latent<A>` | `A := from_input(arch)` |
| core/LatentUpscale | `latent: Latent<A>`, `method: nearest\|bilinear\|bicubic\|area`, `mode: by_factor\|to_size`, `factor, width, height` | `latent: Latent<A>` | hires-fix building block |
| core/VAEEncode | `vae: Vae<A>`, `image: Image`, `tiled: Bool`, `tile_size: Int` | `latent: Latent<A>` | |
| core/VAEDecode | `vae: Vae<A>`, `latent: Latent<A>`, `tiled: Bool`, `tile_size, overlap: Int` | `image: Image` | tiling via diffusers `AutoencoderKL.enable_tiling` parameters |
| core/SetLatentNoiseMask | `latent: Latent<A>`, `mask: Mask` | `latent: Latent<A>` | inpaint |
| core/LatentBatch | `items: Latent<A>…` | `latent: Latent<A>` | batch concat (resizes to the first) |

**Sampling**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/Sampler | §6.4 | `latent: Latent<A>` | SDXL eps/v/v-ztsnr and FLUX flow; CFG rescale |
| core/SamplerAdvanced | Sampler inputs + `add_noise: Bool`, `start_step, end_step: Int`, `return_leftover_noise: Bool` | `latent: Latent<A>` | |
| core/SetFlowShift | `model: Model<A: flux1>`, `mode: dynamic\|fixed`, `base_shift = 0.5`, `max_shift = 1.15`, `shift: Float` | `model: Model<A>` | descriptor change |

**Image**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/LoadImage | `file: File<image/*>` (image widget), `mask_file: File<image/png>` (mask painter, optional) | `image: Image`, `mask: Mask` | mask from alpha or painted mask |
| core/SaveImage | `images: Image`, `filename_prefix: String`, `format: png\|webp\|jpeg` | `files: List<File<image/*>>` | output node; manifest + graph embedded in PNG |
| core/PreviewImage | `images: Image` | `files: List<File<image/png>>` | output node; temp |
| core/ImageScale | `image: Image`, `mode: to_size\|by_factor`, `width, height`, `factor`, `method: lanczos\|bicubic\|bilinear\|area\|nearest`, `crop: none\|center` | `image: Image` | |
| core/UpscaleWithModel | `upscale_model: Opaque<leaxer.core.upscale_model>`, `image: Image`, `tile: Int`, `overlap: Int` | `image: Image` | |
| core/ImageCrop | `image: Image`, `x, y, width, height: Int` | `image: Image` | |
| core/ImageComposite | `destination: Image`, `source: Image`, `x, y: Int`, `mask: Mask` (opt.), `blend: normal\|multiply\|screen\|overlay\|soft_light\|add\|difference\|lighten\|darken`, `opacity: Float` | `image: Image` | composite/blend |
| core/ApplyLUT | `image: Image`, `lut: ModelFile<lut>` (`.cube`), `strength: Float` | `image: Image` | |
| core/ColorAdjust | `image: Image`, `exposure, brightness, contrast, saturation, gamma, hue, temperature, tint: Float`, `curve: String` (Curve widget) | `image: Image` | basic color adjust |
| core/ImageBatch | `items: Image…` | `image: Image` | |
| core/BatchToList, ListToBatch | `Image` ↔ `List<Image>` (also Mask, Latent variants via `T`) | | explicit list/batch conversion |

**Masks and detailing**

| node | inputs | outputs | notes |
|---|---|---|---|
| detect/Detect | `image: Image`, `model: ModelFile<detector.bbox \| detector.segm>`, `threshold: Float`, `labels: String` (filter), `max_detections: Int` | `detections: Opaque<leaxer.core.detections>`, `mask: Mask` | union mask; segm models give per-instance masks |
| detect/SamSegment | `image: Image`, `sam: ModelFile<sam>` (optional → passthrough), `detections: Opaque<…detections>`, `mask_threshold: Float` | `detections: Opaque<…detections>`, `mask: Mask` | box-prompted refinement |
| core/MaskGrow | `mask: Mask`, `pixels: Int` (negative shrinks), `tapered: Bool` | `mask: Mask` | |
| core/MaskFeather | `mask: Mask`, `radius: Int` | `mask: Mask` | Gaussian |
| core/SplitDetections | `detections: Opaque<…detections>`, `order: left_to_right\|area\|confidence`, `limit: Int` | `masks: List<Mask>` | feeds implicit maps |
| core/CropToMask | `image: Image`, `mask: Mask`, `padding: Int`, `target_side: Int`, `multiple_of: Int` | `image: Image`, `mask: Mask`, `crop: Opaque<leaxer.core.crop>` | |
| core/StitchCrops | `base: Image`, `images: List<Image>`, `masks: List<Mask>`, `crops: List<Opaque<leaxer.core.crop>>`, `feather: Int` | `image: Image` | single items are accepted as 1-element lists by the SDK |
| core/FaceDetailer | `image, model, positive, negative, vae, detector, sam (opt.), seed, steps, cfg, sampler, scheduler, denoise, padding, target_side, feather, grow, threshold` | `image: Image`, `mask: Mask` | **subgraph node**: Detect → SamSegment → SplitDetections → (implicit map: MaskGrow → CropToMask → VAEEncode → SetLatentNoiseMask → Sampler → VAEDecode) → StitchCrops |
| core/TiledUpscale | `image, model, positive, negative, vae`, `upscale_model (opt.)`, `upscale_by: Float`, `tile_width, tile_height, tile_padding, mask_blur: Int`, `seam_fix: none\|band\|half_tile\|half_tile_intersections`, `seam_fix_denoise, seam_fix_width, seam_fix_padding`, `seed, steps, cfg, sampler, scheduler, denoise`, `tiled_decode: Bool` | `image: Image` | Ultimate-SD-Upscale-style |

### 13.9 Why a separate detect plugin

`ultralytics` is AGPL-3.0 [src: package metadata] and its detector files are pickles. Keeping it in its
own plugin (same environment group, so it still co-locates on the GPU) keeps the licence boundary and
the unsafe-format approval explicit, and lets the core pack stay dependency-light. `segment-anything` is
Apache-2.0 and SAM checkpoints load with `torch.load`; both detect nodes go through the
`LoadUnsafeModel` approval unless `weights_only=True` loading succeeds.

### 13.10 Example graphs (`examples/`, placeholder model names)

`sdxl-vpred-basic.leaxer.json` (v-pred + zero-terminal-SNR, CFG rescale), `sdxl-lora-hires.leaxer.json`
(LoCon + kohya LoRA stack, wildcard prompt banks, latent hires fix, face detailer, tiled upscale, LUT,
save), `sdxl-retry.leaxer.json` (Retry loop accepting an attempt only when exactly one face is detected: Detect → SplitDetections → ListLength → Compare), `flux-dev-fp8.leaxer.json`,
`flux-schnell-gguf.leaxer.json` (Q4_K_S, sequential offload, T5 on CPU), `flux-base-sdxl-detail.leaxer.json`
(FLUX base pass → decode → SDXL detail pass, mixed families), `flux-inpaint.leaxer.json`.


---

## 14. UI architecture (`leaxer-ui`, `leaxer-tokens`)

### 14.1 Design tokens (`leaxer-tokens`)

One module is the only place with raw colours, sizes and durations. Shape (values are filled in by the
UI lane from the product's design reference; this proposal fixes the API):

```rust
pub enum ColorRole {
    Background, Canvas, SurfaceSunken, Surface, SurfaceRaised, Field,
    Foreground, Muted, Faint, Border, BorderHover, BorderActive,
    Accent, OnAccent, AccentHover, AccentPressed, Ok, Warn, Error,
    CheckerLight, CheckerDark, Label(u8 /*1..=8*/),
}
pub const SURFACE_LADDER: [ColorRole; 4];         // darkest first; hover = +1 step, pressed = −1 step
pub enum SocketRole { Model, Clip, Vae, Conditioning, Latent, Image, Mask, Int, Float, String, Bool,
                      Seed, Opaque, File, ModelFile, Audio, Video }
pub enum Radius { Small, Medium, Large, Full }
pub enum Space { Xxs, Xs, S, M, L, Xl, Xxl }      // returned as Rems
pub enum Size {                                     // returned as Rems unless noted
    ControlHeight, ControlHeightSmall, RowHeight, PanelMinWidth, PanelHeaderHeight,
    NodeDefaultWidth, NodeMinWidth, NodeHeaderHeight, NodeRowHeight, NodePromptMinHeight, NodePreviewMax,
    SocketDiameter, SocketHitRadius, WireWidth, WireWidthEmphasis, RerouteDiameter,
    GridSpacing, GridDot, MarqueeBorder, SelectionOutline, DragThresholdPx, SnapRadiusPx,
}
pub enum Elevation { Flat, Popup, Dialog, Drag }   // -> Shadow { offset, blur, color }
pub enum TypeRole { Ui, UiSmall, UiSmallStrong, Value /* Geist Mono */, Title }
pub enum State { Normal, Hover, Pressed, Selected, Disabled, Focused }
pub enum Motion { Fast, Pop, Sweep, None }         // -> (Duration, Easing); None for direct manipulation
pub const DISABLED_OPACITY: f32; pub const SELECTION_WASH_OPACITY: f32; pub const MARQUEE_FILL_OPACITY: f32;
pub const GHOST_OPACITY: f32; pub const HOVER_WASH_OPACITY: f32;
pub mod zoom { pub const MIN: f32; pub const MAX: f32; pub const LOD_WIDGETS: f32; pub const LOD_LABELS: f32; }

pub fn color(role: ColorRole) -> Hsla;
pub fn socket(role: SocketRole) -> Hsla;
pub fn socket_for(ty: &Type) -> (SocketRole, SocketShape);   // List<T> → T's colour, ring shape
pub fn surface(level: usize, state: State) -> Hsla;          // state recipes on the ladder
pub fn selection_wash(surface: ColorRole) -> Hsla;
pub fn disabled_ink(resting: Hsla) -> Hsla;
pub fn hairline(scale_factor: f32) -> Pixels;                // whole device pixels at 1.0 / 1.25 / 1.5
pub fn font(role: TypeRole) -> (SharedString /*family*/, Rems /*size*/, FontWeight, Rems /*line height*/);
pub fn motion(m: Motion) -> Option<(Duration, Easing)>;      // None when reduced motion is requested
pub fn shadow(e: Elevation) -> Vec<BoxShadow>;
```

- **Theme bridge** (`leaxer-ui/src/theme.rs`): at startup writes `gpui_kit::component::Theme::global_mut(cx)`
  [src] — all `ThemeColor` fields, `font_family` (Inter), `mono_font_family` (Geist Mono), radii,
  `font_size` — from tokens, dark mode only. gpui-kit's `Root` sets the window rem size from
  `theme.font_size` every frame [src], so the token base size is the app's rem.
- Fonts are bundled (`assets/fonts/`) and registered with `cx.text_system().add_fonts(...)` [src].
- `cargo xtask check-tokens` greps `leaxer-ui` for numeric literals inside `px(…)`/`rems(…)`, `rgb(`/`hsla(`
  literals, hex colours and `Duration::from_*` and fails if any are found.

### 14.2 Application shell

- `gpui_kit::application().with_assets(gpui_kit::assets::Assets)`, `gpui_kit::init(cx)`,
  `gpui_kit::open_window(..)` [src]; client-side title bar from gpui-kit.
- `EngineBridge` entity: owns `Arc<LocalEngine>`, drains engine events (§5.9), fans out to panels.
- Actions via `gpui_kit::actions!` [src] + a keymap; key contexts `GraphCanvas`, `Gallery`, `AppMode` so
  canvas shortcuts never fire while a text field inside a node has focus.
- **Dock** (`gpui_kit::component::dock`, `DockArea` + `Panel` trait [src]): default layout — left: Models;
  centre: graph tabs (one per open document, plus subgraph body tabs and App-mode tabs); right: Inspector
  above Outputs; bottom: Queue | Log. Layout persisted with `DockArea::dump/load` [src] into the user
  config.
- Window-size behaviour: at ≥ 1600 px wide all docks are open; between 1100 and 1600 the right dock
  holds Inspector and Outputs as tabs; below 1100 (e.g. 900 px) left and bottom docks collapse to
  toggles and the right dock becomes an overlay sheet. Breakpoints are tokens.

### 14.3 Node canvas

**Element structure.** `GraphCanvas` (an entity, `Panel`) renders `div().track_focus(..).key_context("GraphCanvas")
.child(CanvasElement)`. `CanvasElement` is a custom `Element`:

- `request_layout`: fills the panel.
- `prepaint`: computes the visible graph rect; queries the spatial index; for every visible node at
  widget level of detail builds the node's element tree (header, port rows, gpui-kit widgets, preview)
  and lays it out **as its own root inside `window.with_rem_size(Some(base_rem × zoom), …)`** using
  `AnyElement::layout_as_root(..)` then `prepaint_at(screen_origin)` [src]. GPUI resolves rems when a
  layout node is requested [src], so everything sized in rems — our node chrome and gpui-kit control
  heights and text sizes (`h_8`, `text_sm`) [src] — scales with zoom. Some gpui-kit details are fixed
  pixels (focus ring 3 px, a few paddings) [src]; they stay crisp and do not scale, which is acceptable
  inside the widget LOD band.
- `paint` (back to front): background + grid dots (quads, visible region only, hidden below LOD_LABELS)
  → frames (quads + title) → wires (`PathBuilder::stroke(w)` + `cubic_bezier_to` → `window.paint_path`
  [src]) → nodes (chrome quads, then `element.paint()`) → selection outlines, running/progress/error
  overlays → marquee → dragged-wire ghost and snap highlight → palette anchor.

**Coordinates.** Graph units (layout coordinates) → screen: `screen = (g − view.origin) × zoom`, origin in
graph units at the panel's top-left. Zoom clamps to `zoom::MIN..MAX`; wheel lines zoom around the cursor
(×1.1 per notch); pixel-delta (trackpad) scrolls pan; pinch/ctrl+scroll zooms.

**Deterministic node metrics.** Node size and port anchor positions are computed from tokens and the
spec, without laying out elements: `width = layout.width ∨ NodeDefaultWidth`, header height, one row per
visible port (row height by widget kind; prompt rows use the stored height), preview block when the
node has an image output. Port anchors = node edge × row centre. So wires to culled nodes are exact, hit
testing needs no element tree, and the element layout uses the same metrics (fixed row heights).

**Level of detail.**

| zoom | drawing |
|---|---|
| ≥ `LOD_WIDGETS` (≈ 0.55) | real gpui-kit widgets inside nodes, labels, previews |
| `LOD_LABELS` … `LOD_WIDGETS` | painted chrome: header with shaped title, port dots and names, constant values as text, preview thumbnail; no widget entities |
| < `LOD_LABELS` (≈ 0.3) | rounded rects with header colour strip and state colour; sockets as dots; thin wires; no text |

**Culling for 1000+ nodes.** Uniform-grid spatial index (cell = 512 graph units) updated incrementally
from `DocChanged`; only nodes intersecting the viewport (+ margin) are built/painted; wires are culled by
their Bézier bounding box; wire polylines (16 segments, graph space) are cached per revision for hit
testing; widget entities exist only for nodes drawn at widget LOD and are evicted LRU beyond a cap
(e.g. 200 nodes' worth).

**Sockets and wires.** Socket colour from `tokens::socket_for(type)`; lists draw as rings (shape carries
the list-ness so colour is never the only cue); optional inputs draw hollow. Wires are cubic Béziers
from output to input with horizontal control offsets `max(|dx|/2, token)`, coloured by the source type;
hovered wire and wires of selected nodes use `WireWidthEmphasis`; wires routed through reroutes are
piecewise Béziers. Hover and selection states follow the token state recipes: a hovered node's chrome
steps one surface level up, a selected node gets the accent outline (`SelectionOutline`), a hovered
socket grows to its hit radius, and a hovered wire is drawn with the emphasis width.

**Gesture state machine** (one explicit FSM in `canvas/gesture.rs`):

```rust
enum Gesture {
    Idle,
    Pressed { at: Point<Pixels>, target: Target, button: MouseButton, mods: Modifiers },
    Panning { last: Point<Pixels> },
    Marquee { from: GraphPt, to: GraphPt, mode: SelectMode, base: Selection },
    DraggingNodes { items: Vec<Item>, from: GraphPt, delta: GraphVec },       // transient until release
    DraggingWire { from: PortEnd, cursor: Point<Pixels>, snap: Option<PortEnd>,
                   detached: Option<InPortRef>, compatible: HashSet<PortEnd> },
    DraggingReroute { ids: Vec<RerouteId>, from: GraphPt, delta: GraphVec },
    ResizingNode { id: NodeId, from: GraphPt, start: Size<f32> },
    ResizingFrame { id: FrameId, edge: Edge, start: Rect },
    WidgetCapture,                                       // pointer belongs to a widget until release
    Palette { at: GraphPt, pending: Option<PortEnd> },   // add-node palette open
}
enum Target { Background, NodeHeader(NodeId), NodeBody(NodeId), Port(PortEnd), Wire(InPortRef),
              Reroute(RerouteId), FrameTitle(FrameId), FrameEdge(FrameId, Edge), WidgetSlot(NodeId, PortName) }
```

- Hit testing is done by the canvas in graph space from the deterministic metrics; a press inside a
  widget slot rectangle enters `WidgetCapture` and the canvas ignores the pointer until release, so
  "drag a slider" vs "drag the node" is decided by where the press lands, not by GPUI propagation
  order.
- `Pressed` → moved beyond `DragThresholdPx`: middle button or Space+left → `Panning`; left on background
  → `Marquee` (Shift adds, Ctrl toggles); left on header/body → `DraggingNodes` (selects the node first
  unless already selected; multi-select drag moves all selected nodes, reroutes and frames); left on an
  output port → `DraggingWire` (new link); on a connected input → `DraggingWire` with the existing link
  detached (pick up and re-plug); Alt+drag on a wire → inserts a reroute and drags it; frame title →
  drag the frame and the nodes inside it; frame edge → resize.
- `Pressed` → released without drag: click selects (modifiers as above); double-click background or
  Tab opens the palette; double-click a wire inserts a reroute; double-click a subgraph node opens its
  body tab.
- `DraggingWire`: on start, the set of compatible ports is computed once with `Session::can_connect`
  (type + arch binding); compatible sockets highlight, others dim; snapping only considers compatible
  ports within `SnapRadiusPx`. Release on a compatible port → `Connect` (one transaction, which also
  removes the detached link); release of a new wire on empty canvas → `Palette`
  filtered to nodes with a compatible port, choosing one → `AddNode + Connect` in one transaction;
  release of a picked-up (detached) wire on empty canvas → `Disconnect`; Esc restores it instead.
- **Esc** in any non-Idle state restores the pre-gesture state (transient offsets dropped, detached
  link restored, palette closed) → `Idle`. Esc in Idle clears the selection.
- Commits happen only on release: `MoveNodes`/`MoveReroutes`/`UpdateFrame`/`Connect` as one transaction,
  so each gesture is one undo step.

**Editing commands** (actions in the `GraphCanvas` context): Delete/Backspace → `RemoveNodes` (Shift →
`reconnect: true`); Ctrl+C/X/V → clipboard fragment (§14.4); Ctrl+D duplicate; Ctrl+Z / Ctrl+Shift+Z /
Ctrl+Y → session undo/redo; Ctrl+A select all; F frame selection, Home fit all; Ctrl+G frame around
selection (frames/groups); Ctrl+Shift+G collapse selection to a subgraph; Ctrl+B bypass; Ctrl+M mute;
Ctrl+Enter queue run; right-click → context menu (gpui-kit `context_menu`) with the same commands.

**Add-node palette**: gpui-kit command palette component (`component::command`) fed by
`registry.search(query, filter)` — the same search the MCP `search_nodes` tool uses — with fuzzy match on
title, id, category and comfy alias, showing each candidate's port signature. When opened from a wire
drop, only nodes with a compatible port are listed and the chosen one is auto-connected.

**Reroutes and frames**: reroutes are small dots (`RerouteDiameter`) that can be selected, moved,
deleted and shared by several links; frames are coloured rectangles (colour = a `Label(n)` token) with
a title, drawn under nodes; moving a frame moves contained nodes; frames are layout-only (groups).
Collapse-to-subgraph is the structural grouping.

**Widgets inside nodes** (`canvas/widgets/*`): `WidgetPool` maps `(NodeId, PortName)` to a widget entity
created on first render at widget LOD:

| WidgetHint | implementation |
|---|---|
| slider | gpui-kit `Slider` (log option) + value text |
| number | gpui-kit `NumberInput` |
| text | gpui-kit `Input` |
| prompt | gpui-kit multi-line input (`textarea`) with weight-syntax highlighting; resizable row height |
| select | gpui-kit `Select` |
| toggle | gpui-kit `Switch` |
| seed | composite: number input + mode select (fixed/random/increment) + "new seed" button; shows the last resolved seed |
| color | gpui-kit `ColorPicker` |
| image | thumbnail + pick button (file dialog) + drop target |
| mask painter | thumbnail + "paint" button opening the mask editor tab (brush/eraser, size, hardness, invert, clear; drawn with `paint_path`/quads over the image; saved as PNG next to the graph's inputs) |
| curve | custom canvas widget: draggable control points per channel (master/R/G/B), monotone cubic preview |
| file | path field + browse button |
| model | searchable select over `ModelRegistry::query(kind, arch)` with hash status; drop target for files from the model browser |

Widget changes submit `SetInput` with `coalesce = ("set", node, port)`; `end_coalescing` on pointer-up or
focus-out. External changes (undo, MCP) update widget state on `DocChanged`; a revision guard prevents
echo loops. A linked input shows the source node's name instead of a widget.

**Live previews and run state.** `NodePreview` RGBA8 → swapped to BGRA → `image::Frame` →
`Arc<RenderImage>` [src]; drawn with `paint_image` [src]; the replaced image is released with
`window.drop_image(..)` [src] (otherwise previews would leak atlas memory). Finished outputs show their
thumbnail in the node. `NodeState` drives a header state bar (queued, cached, running with
`step/total` progress, done with time, failed with an error badge whose tooltip shows the message; the
Inspector shows the full detail).

### 14.4 Clipboard and drops

Copy writes a JSON fragment `{ "format": "leaxer.fragment", "version": 1, "nodes", "links", "layout" }`
as text; paste parses it (or a whole graph) and submits `Paste` at the cursor; pasting image data creates
a LoadImage node (image saved to the graph's inputs folder). External drops: PNG with `leaxer.graph` →
open as a new document (Shift: paste as fragment); other images → LoadImage; model files or rows dragged
from the model browser → the matching loader node with the `ModelFile` set.

### 14.5 Panels

- **Outputs (viewer + gallery)**: virtualised thumbnail grid (`v_virtual_list` rows) of `OutputRecord`s,
  filter by document/job; viewer with fit / 1:1 (device-pixel exact: drawn at `size / scale_factor`) /
  zoom-pan; **compare**: side-by-side, swipe (draggable divider; each side painted with a clipped
  `paint_image`), and hold-to-toggle A/B; manifest side panel (seeds, models, timings) with "Open graph
  from this output" and "Reveal file"; files of mime types without a viewer show an icon and open with
  the system default application (`open` crate).
- **Inspector**: the primary selected node's title, type and version (upgrade button when a newer major
  is installed), every input as a form row with the same widget kinds (linked inputs show their source),
  output value metadata (shape, arch, prediction type), cache state, last run time, full error with
  detail; multi-selection edits shared properties (mode, colour).
- **Queue**: jobs with origin (UI/MCP/CLI), state, progress, elapsed; cancel, re-run, clear finished;
  run-count control next to the Run button.
- **Model browser**: gpui-kit `Table` (name, kind, arch, size, hash state, root); search and kind/arch
  filters; drag to canvas; copy hash; reveal in file manager; re-scan.
- **Log console**: virtualised list of `LogRecord` (app, `worker:<env>`, job), level and source filters,
  search, copy, follow-tail.
- **App mode**: a form generated from `doc.interface` — inputs grouped by `group`, widgets chosen from
  `widget`/type, Run and run-count, results gallery for interface outputs, and "Publish as recipe"
  (sets `meta.recipe`, writes to the recipes folder, which exposes it as an MCP tool).
- **Approvals**: pending `ApprovalRequest`s appear as notifications with Approve/Deny (+ remember).

### 14.6 Sizes and scale factors

All layout is in rems and tokens; hairlines use `tokens::hairline(window.scale_factor())` so 1-px lines
land on whole device pixels at 1.5×; images in the viewer are drawn device-pixel exact. The UI lane
captures the main window, a 200-node graph, the gallery compare view and app mode at window widths
≈ 2000 px and ≈ 900 px, each at scale factors 1.0 and 1.5, and fixes what looks wrong.


---

## 15. Windows considerations

| concern | design response |
|---|---|
| No CUDA IPC | GPU chains co-locate in one worker by environment (§11.2); cross-worker data goes GPU→CPU→shm→CPU→GPU only on cross-environment edges; protocol never assumes device pointers can be shared |
| Shared memory | named file mappings (`CreateFileMappingW`); the creator keeps its handle until `TransferDone` (a mapping dies with its last handle) |
| Local IPC | named pipe `\\.\pipe\leaxer-engine-<sid hash>` with a current-user DACL + token file; never TCP |
| Process lifetime | workers in a Job Object with kill-on-close; graceful `Shutdown` first, then `TerminateProcess` |
| MAX_PATH | data root `%LOCALAPPDATA%\Leaxer`, environments `…\e\<8 hex>`, uv cache `…\uvc`, Python `…\py`; Rust uses verbatim paths automatically for long paths [mem]; model paths handed to Python are `\\?\`-prefixed when longer than 240 chars |
| File locking | stop an environment's worker before `uv sync`; env lock file; plugin updates by path need no sync; outputs written to temp name then renamed |
| Antivirus scanning | first worker start can be slow (thousands of `.pyd/.dll` files scanned): the UI shows "starting Python environment" with elapsed time instead of looking hung; documentation suggests an exclusion for the data folder; model files are opened read-only and memory-mapped (no copies) |
| Console vs GUI subsystem | one `leaxer.exe` built with the Windows GUI subsystem (no console flash on launch); CLI subcommands call `AttachConsole(ATTACH_PARENT_PROCESS)` so output appears in the invoking terminal; `leaxer mcp` uses the stdio pipes the MCP client provides, which a GUI-subsystem process receives normally. Caveat: `cmd.exe` does not wait for GUI-subsystem programs (see open question) |
| Credentials | OS keychain via `keyring` (Credential Manager / Secret Service / Keychain), never in graph files or configs; used for Hugging Face tokens for downloads |
| PyTorch on Windows | CUDA wheels from the PyTorch index; no Triton/`torch.compile` reliance; SDPA attention; `expandable_segments` is Linux-only so not set; bitsandbytes NF4 is optional and disabled with a clear message if the wheel is unavailable |
| DPI | per-monitor scale factors handled by GPUI; all sizes in rems/tokens; hairline snapping per scale |
| Line endings / paths in documents | graph files store forward-slash relative paths; absolute paths only in user config |

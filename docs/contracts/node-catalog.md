# Contract: node catalog

Generated manifests (`python/plugins/*/graft-plugin.json`) are the final word on
ports, defaults and constraints; this catalog fixes the node set, port names and types everything builds against (example graphs, UI fixtures, MCP docs).
Graft has no LLM or remote-API nodes.

## 1. Plugins

| Plugin | Runs in | Contents |
|---|---|---|
| `graft.std` | Rust, in-process | primitives, strings, wildcards, math, compare, lists, switch |
| `graft.flow` | Rust, in-process | Map, Loop, If, Retry |
| `graft.core` | Python worker (`torch` group) | loaders, conditioning, latent, sampling, image, mask primitives (grow, feather, crop, stitch), tiled upscale, FLUX |
| `graft.detect` | Python worker (`torch` group) | Detect (ultralytics bbox/segm), SamSegment, SplitDetections, the `graft.detect.detections` opaque type and the FaceDetailer subgraph node; `requires: {"graft.core": "^0.1"}` (FaceDetailer calls core nodes). Separate plugin because ultralytics is AGPL-3.0 and detector files are pickles; removing it removes every node that needs detection, and no core node depends on it |

## 2. Nodes

Type ids are `graft.std@1.0/…` (Rust primitives), `graft.flow@1.0/…` (Rust control flow),
`graft.core@1.0/…` (Python core pack), `graft.detect@1.0/…` (Python detect plugin). `A` is an arch
variable. Defaults and constraints not shown here are fixed by the generated manifests.

**Rust primitives and control flow** (`graft.std`, `graft.flow`): listed in
[std-nodes.md](std-nodes.md).

**Loaders (Python, core)**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/LoadCheckpoint | `ckpt: ModelFile<checkpoint>`, `prediction: auto\|eps\|v\|v_ztsnr`, `dtype: auto\|fp16\|bf16` | `model: Model<A>`, `clip: Clip<A>`, `vae: Vae<A>` (`caps_from: ckpt`) | `A := arch(ckpt)` (SDXL today); `auto` uses the `v_pred/ztsnr` markers; the file is read once and its UNet, both text encoders and VAE are three manager entries (loaders `graft_core.sdxl_unet`, `sdxl_clip`, `kl_vae`) |
| core/LoadVAE | `vae: ModelFile<vae>`, `dtype: auto` | `vae: Vae<A>` (`caps_from: vae`) | SD-family 4-ch incl. both kinds of "decoder-only" files, and the FLUX AE (16-ch); `A := arch(vae)` (4 channels `sdxl`, 16 channels `flux1`); the descriptor carries `can_encode` and `latent_channels`, an encoder-less file keeps no encoder module |
| core/LoadLoRA | `model: Model<A>`, `clip: Clip<A>` (optional), `lora: ModelFile<lora>`, `strength_model: Float`, `strength_clip: Float`, `apply: String` (advanced: `auto` \| `side_path` \| `bake`) | `model: Model<A>`, `clip: Clip<A>` | kohya (also dynamic rank), musubi-tuner, ai-toolkit, PEFT, DiffSynth, LoCon (+Tucker), LoHa, LoKr, OFT, BOFT, GLoRA, full diff, bias-only, DoRA; SDXL and FLUX kohya/XLabs/diffusers, DiT families through `loras.vocab`; chain to stack; strength 0 returns the input handle; any unmatched key fails with the mapping report |
| core/ApplyModelPatch | `model: Model<A>`, `patch: ModelFile<model_patch>`, `strength: Float = 1`, `kind: String = auto` (advanced) | `model: Model<A>` | attaches a model patch file to the network's patch points for its sampler runs (`patches.model_patch`; kinds come from plugins); chain to stack |
| core/ApplyControlPatch | `positive: Conditioning<A>`, `negative: Conditioning<A>` (optional), `patch: ModelFile<model_patch>`, `image: Image`, `strength: Float = 1`, `start_percent: Float = 0`, `end_percent: Float = 1`, `vae: Vae<A>` (optional), `resize: crop\|fit\|stretch` (advanced) | `positive`, `negative: Conditioning<A>` | control patches that take a map (`patches.control`): Fun ControlNet Union for `zimage` (2.1 and 2.1 lite), `qwen_image` (2512) and `qwen_image21` (map encoded by the wired VAE at the sampling size), Anima ControlNet-LLLite v2 (map in pixels); records on the entries (`patch_control` extras), run as a sampler extension inside every sampling path; control modes only (inpainting releases refused); chain to stack; strength 0 returns the inputs |
| core/LoadUpscaleModel | `file: ModelFile<upscale>` | `upscale_model: Opaque<graft.core.upscale_model>` | spandrel; weights only (safetensors, or torch files read with `weights_only=True`; a file that holds anything else is refused, as for every pickled model); the opaque value is its plain state dict |
| core/ClipSetLastLayer | `clip: Clip<A: sdxl>`, `last_layer: Int (−1…−24)` | `clip: Clip<A>` | descriptor change only (`descriptor.last_layer`, the key is unchanged); −1 is the raw last layer (no final norm), which SDXL checkpoints were not trained on: it renders texture, −2 (default) and −3 render normally |
| core/LoadFluxModel | `file: ModelFile<diffusion_model>`, `weight_dtype: auto\|bf16\|fp8_e4m3fn\|fp8_e5m2`, `quantize: none\|nf4`, `memory_mode: auto\|gpu\|model_offload\|sequential_offload` | `model: Model<A>` | FLUX.1 dev/schnell; safetensors or GGUF; `A := arch(file)` |
| core/LoadFluxTextEncoders | `clip_l: ModelFile<text_encoder>` (picker arch `clip_l`), `t5: ModelFile<text_encoder>` (picker arch `t5xxl`), `t5_dtype: auto\|fp16\|fp8_e4m3fn`, `device: auto\|gpu\|cpu` | `clip: Clip<flux1>` | T5 may be GGUF |

**Conditioning**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/TextEncodeSDXL | `clip: Clip<sdxl>`, `text: String (prompt widget)`, `width, height, crop_w, crop_h, target_width, target_height: Int` (default 1024/0), `weighting: comfy\|a1111` | `conditioning: Conditioning<sdxl>` | both encoders, size/crop conditioning, weights, BREAK; negatives are a second encode wired to `negative` |
| core/TextEncodeFlux | `clip: Clip<flux1>`, `clip_text: String`, `t5_text: String` (empty = same as clip_text), `guidance: Float = 3.5`, `max_length: String = auto` (`auto \| 256 \| 512`, advanced; `arch_defaults: {flux1: 512, flux1.schnell: 256}`) | `conditioning: Conditioning<flux1>` | distilled guidance as an input; ignored by schnell; T5 length rule in §4.5 |
| core/FluxGuidance | `conditioning: Conditioning<flux1>`, `guidance: Float` | `conditioning` | |
| core/ConditioningCombine | `items: Conditioning<A>…` | `conditioning: Conditioning<A>` | entries averaged at sampling (regional entries composited, §4.4 Regional conditioning) |
| core/ConditioningConcat | `to: Conditioning<A>`, `from: Conditioning<A>` | `conditioning` | token-axis concat |
| core/ConditioningSetMask | `conditioning: Conditioning<A>`, `mask: Mask`, `strength: Float = 1` (0–10), `set_cond_area: default\|mask_bounds` | `conditioning` | every entry gets `CondEntry.mask` / `mask_strength` / `set_cond_area` (§4.4 Regional conditioning); ComfyUI's `mask bounds` accepted |
| core/ConditioningSetArea | `conditioning: Conditioning<A>`, `x, y: Int = 0`, `width, height: Int = 512` (pixels, step 8), `strength: Float = 1` | `conditioning` | `CondEntry.area` in latent cells (pixels / the family's downscale) |
| core/ConditioningSetAreaPercent | `conditioning: Conditioning<A>`, `x, y: Float = 0`, `width: Float = 0.5`, `height: Float = 1` (fractions), `strength: Float = 1` | `conditioning` | `CondEntry.area` with `area_unit = fraction` |

**Latent**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/EmptyLatent | `arch: String` (an image family), `preset: String` (buckets such as 1024×1024 and 832×1216, then 1920×1080, 2560×1440, 3840×2160 and their portrait forms, and custom), `width, height, batch: Int` | `latent: Latent<A>` | `A := from_input(arch)`; the app offers the presets up to the family's `max_pixels` |
| core/LatentUpscale | `latent: Latent<A>`, `method: nearest\|bilinear\|bicubic\|area`, `mode: by_factor\|to_size`, `factor, width, height` | `latent: Latent<A>` | hires-fix building block |
| core/VAEEncode | `vae: Vae<A>` (`requires: [encoder]`), `image: Image`, `tiled: Bool`, `tile_size: Int` | `latent: Latent<A>` | a truly decoder-only VAE is a compile-time error (`vae.no_encoder`) |
| core/VAEDecode | `vae: Vae<A>`, `latent: Latent<A>`, `tiled: Bool`, `tile_size, overlap: Int`, `crop_to: String` (empty, or WxH) | `image: Image` | `crop_to` crops the centre; the compiler sets it for a size the family cannot sample; tiling sets diffusers `AutoencoderKL`'s tile size, latent tile size and overlap factor (square tiles of `tile_size` px overlapping by `overlap` px; encode uses `tile_size`, overlap ¼) for the call and restores them |
| core/SetLatentNoiseMask | `latent: Latent<A>`, `mask: Mask` | `latent: Latent<A>` | inpaint |
| core/LatentBatch | `items: Latent<A>…` | `latent: Latent<A>` | batch concat (resizes to the first) |

**Sampling**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/Sampler (1.3) | `model: Model<A>`, `positive`, `negative` (opt.): `Conditioning<A>`, `latent: Latent<A>`, `seed: Seed`, `steps`, `cfg`, `sampler`, `scheduler`, `denoise`, `cfg_rescale` (advanced), `region: Opaque<graft.core.crop>` (opt., advanced), `sigmas: List<Float>` (opt., advanced), `model_2: Model<A>` (opt., advanced), `cfg_2: Float` (advanced, -1 = cfg) | `latent: Latent<A>` | SDXL eps/v/v-ztsnr and flow families; CFG rescale and the family's CFG mode (families.md §6); `region` places the latent in a larger frame (source rectangle and image size of the crop) for sampler extensions (control-media.md §8); `model_2` is the second expert of a two-expert model, taking over at the family's boundary with `cfg_2` |
| core/SamplerAdvanced (1.3) | Sampler inputs (incl. `region`) + `add_noise: Bool`, `start_step, end_step: Int`, `return_leftover_noise: Bool` | `latent: Latent<A>` | |
| core/SetFlowShift | `model: Model<A: flux1>`, `shift_mode: dynamic\|fixed\|sigma_shift`, `base_shift = 0.5`, `max_shift = 1.15`, `shift: Float` | `model: Model<A>` | descriptor change |
| core/ModelSamplingOverride | `model: Model<A>`, `prediction: auto\|eps\|v\|v_ztsnr\|flow`, `shift_mode: auto\|none\|fixed\|dynamic\|sigma_shift`, `shift`, `base_shift`, `max_shift` (advanced) | `model: Model<A>` | descriptor change; a flow model refuses eps/v, a discrete one flow and every shift |
| core/AdaptiveProjectedGuidance, CFGZeroStar, TangentialDampingCFG, MahiroGuidance, FreSca | `model: Model<A>` + the method's parameters | `model: Model<A>` | sampler hook on the descriptor (§4.4 Guidance methods); need a negative and CFG > 1 |
| core/StepCache | `model: Model<A>`, `method: auto\|fbcache\|teacache`, `threshold = 0.1`, `start_percent = 0.2`, `end_percent = 0.9`, `max_consecutive_skips = 3` (advanced, 0 = no limit) | `model: Model<A>` | sampler hook `step_cache` on the descriptor (§4.4 Step cache); threshold 0 never skips |
| core/SeamlessTiling | `model: Model<A>`, `tile_x, tile_y: Bool = true` | `model: Model<A>` | descriptor change (`seamless`); Qwen-Image and H3-Image, another model is refused; off on both axes gives the model as it came |
| core/SeamlessTilingVAE | `vae: Vae<A>`, `tile_x, tile_y: Bool = true` | `vae: Vae<A>` | descriptor change (`seamless`); encode and decode see the other side of the picture at each edge |
| core/PerturbedAttentionGuidance, SkipLayerGuidance | `model: Model<A>`, `scale`, `layers` (+ SLG `start_percent`, `end_percent`) | `model: Model<A>` | one more conditional pass per step |
| core/SelfAttentionGuidance, FreeU | `model: Model<A>` (UNet families) + parameters | `model: Model<A>` | SAG: one more pass per step; FreeU: the UNet's own FreeU for the run |
| core/NormalizedAttentionGuidance | `positive`, `negative: Conditioning<A>`, `scale = 5`, `tau = 2.5`, `alpha = 0.25` | `positive: Conditioning<A>` | NAG extras on the positive entries; works at CFG 1 |
| core/PerpNegGuidance | `positive`, `empty: Conditioning<A>`, `neg_scale = 1` | `positive: Conditioning<A>` | Perp-Neg extras on the positive entries; needs a negative and CFG > 1 |

**Image**

| node | inputs | outputs | notes |
|---|---|---|---|
| core/LoadImage | `file: File<image/*>` (image widget), `mask_file: File<image/png>` (mask painter, optional) | `image: Image`, `mask: Mask` | mask from the painted file (its alpha when it has transparency, else its luminance; painted/white = selected, resized to the image), else from the image's alpha (transparent = selected), else empty; animations load as a batch (up to 256 frames of one size); EXIF orientation applied |
| core/SaveImage | `images: Image`, `filename_prefix: String`, `folder: String` (every save node has it; empty = the outputs folder), `format: png\|webp\|jpeg`, `quality: Int` (advanced) | `files: List<File<image/*>>` | output node; `<prefix>_NNNNN.<ext>` continuing the highest number; the prefix may name sub-folders but only plain segments are used (no `..`, drive or root); PNG embeds the manifest and graph as compressed iTXt chunks, webp and jpeg only get the sidecar; `quality` is for webp and jpeg (100 = lossless webp) |
| core/PreviewImage | `images: Image` | `files: List<File<image/png>>` | output node; temp |
| core/ImageScale | `image: Image`, `mask: Mask` (opt.), `mode: to_size\|by_factor`, `width, height`, `factor`, `method: lanczos\|bicubic\|bilinear\|area\|nearest`, `crop: none\|center` | `image: Image`, `mask: Mask` | the mask is scaled and cropped like the image (all ones without one) |
| core/UpscaleWithModel | `upscale_model: Opaque<graft.core.upscale_model>`, `image: Image`, `tile_size: Int`, `overlap: Int` | `image: Image` | |
| core/ImageCrop | `image: Image`, `mask: Mask` (opt.), `x, y, width, height: Int`, `from_center: Bool` | `image: Image`, `mask: Mask` | lossless slice; the box is trimmed to the image (none of it inside is an error); the mask is cut like the image (all ones without one) |
| core/ImageOffset | `image: Image`, `x, y: Float = 50` (per cent) | `image: Image` | rolls the picture around its edges |
| core/ImageToMaterialTatami | `image: Image`, `model: Model<qwen_image>`, `base_color_lora, normal_lora, height_lora, roughness_lora, ao_lora: ModelFile<lora>`, `albedo, depth, normals: Conditioning<A>`, `albedo_vae, depth_vae, normals_vae: Vae<A>`, `tile_x, tile_y: Bool = true` | `base_color, normal, height, roughness, ao: Image` | one step without noise per map ([family page](../families/tatami.md)); OpenGL normals; height 0 to 1, high is white |
| core/ImageComposite | `destination: Image`, `source: Image`, `x, y: Int`, `mask: Mask` (opt.), `blend: normal\|multiply\|screen\|overlay\|soft_light\|add\|subtract\|difference\|lighten\|darken`, `opacity: Float` | `image: Image` | "Paste image"; utils Blend uses the same blend modes |
| core/ApplyLUT | `image: Image`, `lut: ModelFile<lut>` (`.cube`), `strength: Float` | `image: Image` | |
| core/ColorAdjust | `image: Image`, `exposure, brightness, contrast, saturation, gamma, hue, temperature, tint, sharpness: Float`, `curve: String` (Curve widget) | `image: Image` | basic color adjust |
| core/ImageBatch | `items: Image…` | `image: Image` | |
| core/BatchToList, ListToBatch | `batch: T` → `items: List<T>`; `items: List<T>` → `batch: T`; `T` is bounded to Image, Mask, Latent<sdxl>, Latent<flux1> | | explicit list/batch conversion; joining keeps list order, later images and masks are resized to the first, latents must agree in shape and architecture |

**Masks and detailing**

| node | inputs | outputs | notes |
|---|---|---|---|
| detect/Detect | `image: Image`, `model: ModelFile<detector>`, `threshold: Float`, `labels: String` (filter), `max_detections: Int` | `detections: Opaque<graft.detect.detections>`, `mask: Mask` | union mask; a segmentation model gives per-instance masks, a box model filled boxes (decided by the network's head, which matches the registry's `subtype` badge); one image per call (a batch is refused, convert it to a list and map); `labels` is a comma separated list of class names (an unknown name is an error); `threshold` default 0.5, `max_detections` default 20 (the best scores are kept) |
| detect/SamSegment | `image: Image`, `sam: ModelFile<sam>` (optional → passthrough), `detections: Opaque<…detections>`, `mask_threshold: Float` | `detections: Opaque<…detections>`, `mask: Mask` | box-prompted refinement: each box plus a positive point at its centre prompts one mask (a box alone gives patchy masks when it holds a face and hair); without a SAM file the detections pass through; `mask_threshold` is the logit cut (default 0) |
| core/MaskGrow | `mask: Mask`, `pixels: Int` (negative shrinks), `tapered: Bool` | `mask: Mask` | `tapered` alternates plus-shaped and square steps (an octagonal footprint that rounds corners), otherwise a square footprint; within +-1024 px; the border replicates, so a mask touching it keeps its edge |
| core/MaskFeather | `mask: Mask`, `radius: Int` | `mask: Mask` | Gaussian, sigma = radius / 2, replicated border |
| core/RectangleMask | `width, height: Int = 1024`, `x, y: Float = 0`, `rect_width: Float = 0.5`, `rect_height: Float = 1` (fractions), `feather: Int = 0` (pixels) | `mask: Mask` | 1 inside the rectangle; edges on the picture's border stay hard |
| detect/SplitDetections | `detections: Opaque<…detections>`, `order: left_right\|area\|score`, `limit: Int` | `masks: List<Mask>` | feeds implicit maps; `limit` 0 keeps all; one `[1, H, W]` mask per instance (filled box when the detections hold no masks); empty detections give an empty list |
| core/CropToMask | `image: Image`, `mask: Mask`, `padding: Int`, `target_side: Int`, `multiple_of: Int` | `image: Image`, `mask: Mask`, `crop: Opaque<graft.core.crop>` | an empty mask is an error; `target_side` 0 keeps the cut size; the crop is a square where the image allows; the opaque is JSON only (source rectangle, resized size, image size) |
| core/StitchCrops | `base: Image`, `images: List<Image>`, `masks: List<Mask>`, `crops: List<Opaque<graft.core.crop>>`, `feather: Int` | `image: Image` | single items are accepted as 1-element lists by the SDK; the three lists pair by position, empty lists return the base; `feather` softens each mask in image pixels after it is resized to its region |
| detect/FaceDetailer | `image, model, positive, negative, vae, detector, sam (opt.), seed, steps, cfg, sampler, scheduler, denoise, padding, target_side, feather, grow, threshold` | `image: Image`, `mask: Mask` | **subgraph node** of `graft.detect` (`subgraphs/face_detailer.graft.json` in that plugin): Detect → SamSegment → SplitDetections → (implicit map: MaskGrow → CropToMask → VAEEncode → SetLatentNoiseMask → Sampler → VAEDecode) → StitchCrops; 1.1: `CropToMask.crop` → `Sampler.region`, so control maps and adapter masks are cut to each face |
| core/TiledUpscale | `image, model, positive, negative (opt.), vae`, `upscale_model (opt.)`, `upscale_by: Float`, `tile_width, tile_height, tile_padding, mask_blur: Int`, `seam_fix: none\|band\|half_tile\|half_tile_intersections`, `seam_fix_denoise, seam_fix_width, seam_fix_padding`, `seed, steps, cfg, sampler, scheduler, denoise`, `tiled_decode: Bool` | `image: Image` | Ultimate-SD-Upscale-style; every tile samples with its padded rectangle in the upscaled frame as `region` |

## 3. Sampling, conditioning and parity rules

Parity with established tools is defined operationally (same seed → same CPU noise tensor, same sigma
tables, same denoiser formulas, same text-encoder layer and padding rules), using public papers and
MIT/Apache code (k-diffusion, UniPC, diffusers) as references. GPL code is a behavioural reference
only; nothing is copied.

## 4. Implementation notes (binding where they state behaviour)

### 4.2 Component loading (no pipelines, no network)

Shared loader utilities in `graft_core/loading/`:

- `open_state_dict(path)` — safetensors `safe_open` (memory-mapped), or GGUF via the `gguf` reader.
- **Load each file once and split by prefix.** For an SDXL single-file checkpoint:
  `model.diffusion_model.*` → UNet, `first_stage_model.*` → VAE, `conditioner.embedders.0.transformer.*` →
  CLIP-L (already Hugging Face names), `conditioner.embedders.1.model.*` → OpenCLIP bigG.
- Convert names with diffusers' single-file converters (`convert_ldm_unet_checkpoint`,
  `convert_ldm_vae_checkpoint`, `convert_open_clip_checkpoint`, `convert_flux_transformer_checkpoint_to_diffusers`
  — all present in diffusers 0.43.0 `loaders/single_file_utils.py`).
- Build modules from **vendored configs** (`graft_core/configs/{sdxl,flux1-dev,flux1-schnell,flux-ae,
  clip-l,t5-xxl}/config.json` + tokenizer files) with `from_config()` under meta-device init, then
  `load_state_dict(assign=True)` so per-tensor dtypes from the file are kept (essential for fp8).
  We do not call `from_single_file()` for SDXL because it re-reads the whole file per component and,
  without a local `config=`, fetches configs from the Hub (gated for FLUX). GGUF transformers take the
  same path: the `gguf` reader returns quantised tensors as diffusers' `GGUFParameter` (block rows +
  quant type), the same converter renames them (its splits and concatenations act on whole rows), and
  the quantised linears become diffusers' `GGUFLinear` — the layer `from_single_file`'s GGUF quantizer
  installs — so one read, one strict load report and no hub code path serve every format.
- dev and schnell configs differ by `guidance_embeds` (true/false); both
  use 19 double + 38 single blocks, `joint_attention_dim 4096`, `pooled_projection_dim 768`.
- Latent conventions stored with the arch: SDXL VAE scale 0.13025; FLUX AE `scale 0.3611`,
  `shift 0.1159`, 16 channels. `LatentValue.samples` is always in model space
  (`(z - shift) * scale`); VAE nodes own the conversion.
- SDXL VAE numerics: decode in bf16 where supported, else fp32 (the original SDXL VAE overflows in fp16).

### 4.3 Model descriptors

```json
{ "loader": "graft_core.loaders.sdxl:unet",
  "file": { "sha256": "…", "path": "<resolved by host>" },
  "dtype": "fp16", "memory_mode": "auto",
  "sampling": { "kind": "discrete", "prediction": "v", "ztsnr": true },
  "patches": [ { "kind": "lora", "file": { "sha256": "…" }, "strength": 0.8, "targets": "unet" } ] }
```

Descriptor keys every family uses the same way (`graft_core.family.descriptor.DESCRIPTOR_KEYS`): `loader, key, arch, family,
variant, name, bytes, path | components{name: {path, sha256}}, sha256, dtype, storage, compute_dtype, quant{format, ...},
memory_mode, residency, sampling{...}, latent{...}, patches, patched_key, lora_role, attention, compile`; a VAE
descriptor names its VAE registry entry with `vae` (default `kl`, families.md §3).

Keys: `base key = (loader, file hash, dtype, quantisation)` names the weights and is the handle's `key` (the model
manager's entry), also after LoRA patches; the descriptor's `patched_key = base key + sha256(patches, strengths)`
names the patched weights. The model manager keeps base weights resident and the node that runs the module brings
it to the descriptor's patch set (§4.5 below), so switching LoRA strength never reloads the base.

A patch entry: `{"kind": "lora", "file": {"sha256", "path", "name"}, "strength", "targets": "unet" | "transformer" |
"clip", "apply": "auto" | "side"}`; the descriptor also carries `lora_role: model | clip`. A clip entry's module
exposes its towers as attributes `clip_l`, `clip_g` (SDXL) and `clip_l`, `t5` (FLUX); file namespace `te1` is CLIP-L,
`te2` is CLIP-G (SDXL) or T5-XXL (FLUX).

The `sampling` block tells the sampling nodes how to drive the network (the manager entry's module is the
network itself: a diffusers `UNet2DConditionModel` or `FluxTransformer2DModel`):

| `kind` | fields | default when the block is missing |
|---|---|---|
| `discrete` | `prediction: eps \| v`, `ztsnr: bool` | the family's `SamplingDefaults` (families.md §1); `sdxl`: eps, no ztsnr |
| `flow` | `guidance: bool` (the network embeds distilled guidance), `shift`: `{mode: dynamic, base_shift, max_shift, base_seq, max_seq, terminal}` \| `{mode: fixed, mu}` \| `{mode: empirical, fn}` \| `{mode: shift, shift}` \| `{mode: sigmas, list}` \| `{mode: logit_normal, mu, std}` \| `{mode: none}` (families.md §6) | `flux1.schnell`: no shift, no guidance; other `flux1`: dynamic 0.5 / 1.15 with guidance |

Flow descriptors may name `compute_dtype` (default bf16). `SetFlowShift` returns a handle with the same key
(same weights) and a new `sampling.shift`.

### 4.4 Sampling core (`graft_core/sampling/`)

- **Model sampling objects** (k-diffusion denoiser style; `model_sampling.py`), each with an ascending
  σ table, continuous table index ↔ σ, `c_in`, model time, `to_x0` / `from_x0` and `noised`:
  - `DiscreteEps/DiscreteV` (`DiscreteSchedule`): σ table from `scaled_linear` betas (0.00085 → 0.012,
    1000 steps); `c_in = 1/√(σ²+1)`; eps: `x0 = x − σ·ε`; v: `x0 = x/(σ²+1) − σ·v/√(σ²+1)`; timestep from σ
    by log-σ interpolation over the table.
  - **Zero-terminal-SNR**: rescale `√ᾱ` so the final step has SNR 0 (Lin et al. 2023), clamping the final
    ᾱ to a tiny ε so σ_max stays finite (≈ 4.5e3); only for v-prediction models flagged `ztsnr`.
  - `Flow` (FLUX, `FlowSchedule`): `x_σ = (1−σ)·x0 + σ·ε`, model predicts velocity, `x0 = x − σ·v`; σ ∈ (0,1].
    The diffusers FLUX transformer takes `timestep = σ` and multiplies by 1000 internally, as it does for
    `guidance` (pass the raw guidance value). Latents are packed 2×2 into tokens with image ids;
    text ids are zeros. The table holds 1000 shifted σ at `t = (i+1)/1000`; the table index is `1000·t − 1`.
  - **Timestep shift (FLUX)**: `σ(t) = e^μ / (e^μ + (1/t − 1))` with `μ = lerp over image tokens: 0.5 at
    256 → 1.15 at 4096` (tokens = h·w/(16·16) in pixels) for dev; schnell uses no shift — matches the BFL
    reference (`shift=(name != "flux-schnell")`). `SetFlowShift` overrides base/max shift or fixes μ.
- **Schedulers** (`schedulers.py`) produce σ sequences from the model's σ table: `normal` (uniform in table
  index from σ_max to σ_min), `sgm_uniform` (uniform over n+1 then drop last), `simple` (strided table picks
  `table[−(1 + ⌊k·N/n⌋)]`; on flow models with `1000 % steps == 0` this is exactly the reference grid
  `linspace(1, 0)` shifted), `karras` (ρ = 7), `exponential` (log-uniform), `beta` (table indices at
  `scipy.stats.beta.ppf(1 − k/n)`, α = β = 0.6, repeated indices dropped), `kl_optimal` (Sabour et al. 2024,
  σ_i = tan((1 − i/(n−1))·atan σ_max + i/(n−1)·atan σ_min); written in `ext/guiders/solvers.py`); all append 0. `denoise < 1`:
  build `round(steps/denoise)` steps and keep the last `steps`; `denoise = 0` returns the latent unchanged.
  On zero-terminal-SNR models the `karras` and `exponential` curves of a run with `denoise < 1` end at the σ_max of
  the table without the rescale (≈ 14.61) instead of ≈ 4518.8, so a low-denoise pass (hires fix, tiled upscale,
  img2img) starts at the same σ as on other SDXL models (karras, 20 steps at 0.3: σ ≈ 0.33). ComfyUI cuts these
  passes from the 4518.8 curve and starts them near σ 10, close to pure noise, which redraws the picture. A full
  run (`denoise = 1`) keeps σ_max ≈ 4518.8.
- **Samplers** (`samplers.py`, ported from k-diffusion, MIT, with attribution; `res_multistep` and `er_sde` written
  from their papers): `euler`, `euler_ancestral`,
  `dpmpp_2m`, `dpmpp_2m_sde` (midpoint), `dpmpp_sde` (two stages, r = ½), `dpmpp_3m_sde`, `ddim` (the
  deterministic first-order step — the same update as Euler in σ-space, kept as a named choice), `uni_pc`
  (UniPC-bh1, B(h) = −h, from the paper/official MIT code: data prediction, order 3 with lower orders for
  the first and last steps, the corrector reusing the next step's model output). On flow models `uni_pc` is the
  releases' solver (Wan's `FlowUniPCMultistepScheduler`): order 2, bh2, B(h) = expm1(−h), on the scheduler's own σ.
  On the SD family `uni_pc` is the same algorithm on the same σ as
  ComfyUI's `uni_pc`, so an imported KSampler keeps its meaning: the schedule is built for `steps + 1` and
  its second-to-last σ dropped (`drops_penultimate`, before denoise slicing), a final σ of 0 is solved as
  1e-3 (the last step is a predictor-only step to it, no model call) and the result is divided by α(1e-3);
  a non-zero final σ (an `end_step` split with leftover noise) returns the latent at that σ unscaled, so the
  next sampler of a chain starts on the noising path. `res_multistep` (RES, Zhang et al. 2023): the second-order
  multistep exponential integrator in data prediction with the exact φ₁/φ₂ coefficients of a line through the last
  two x0 estimates (first step first order, a final σ of 0 returns x0). `er_sde` (ER-SDE-Solver, Cui et al. 2023):
  the extended reverse-time SDE solver up to third order with the paper's noise scale φ(r) = r·(e^(r^0.3) + 10) in
  r = σ/α, its integrals by the trapezoid rule in log r, fresh Gaussian noise from the ancestral generator. Both
  run in both spaces; on an analytic Gaussian denoiser `res_multistep` converges at order 2 and `er_sde` samples
  the data's mean and spread. Every sampler drops its step's tensors before the next model call.
  `heun` (Karras et al. 2022, Algorithm 1 without churn: an Euler step, a second call at the next σ, the mean slope;
  plain Euler on the last step) and `lcm` (consistency-model multistep: the x0 estimate noised to the next σ with
  fresh ancestral noise) are written in `ext/guiders/solvers.py` and registered at the end of `samplers.py`.
  The ComfyUI alias passes `sampler_name` through unchanged; a name outside the twelve (`uni_pc_bh2`,
  `lms`, …) is an invalid choice at import, never a silent substitute. All share the signature
  `sample(denoise_fn, x, sigmas, *, noise: NoiseSource, callback, space, **opts)`. The multistep and SDE
  samplers are written in the general data-prediction form with `x = α·x0 + σ·ε` and `λ = log(α/σ)`
  (`space.py`): α = 1 for the SD family (k-diffusion's formulas), α = 1 − σ for flow, which makes them exact
  for FLUX; at σ = 1 λ is evaluated with α clamped to 1e-4. `euler_ancestral` on flow models uses the
  rectified-flow re-noising variant: Euler to `σ_down = σ'·(1 + (σ'/σ − 1)·η)`, scale by `α'/α_down`, add
  noise `√(σ'² − (α'·σ_down/α_down)²)`.
- **Agreement with ComfyUI's sampler code** (differential check, its sources called in-process with Graft's
  denoiser, σ and noise source): on the SD family (α = 1) every sampler equals ComfyUI's function to float64
  rounding on an analytic Gaussian denoiser (`uni_pc` to 1e-5: the reference computes in float32) and every
  schedule equals `KSampler.calculate_sigmas` to 1e-6 relative; on the real SDXL models, ComfyUI's sampler fed
  the x0 sequence of Graft's run queries the network at the same inputs at every call (relative difference
  ≤ 4e-7, `uni_pc` ≤ 6e-6) and ends on the same latent (`uni_pc` within 2e-5). Two live runs differ by more
  than that only because the network amplifies float-order differences: a 1e-6 change of the initial latent
  moves the final SDXL latent by 3–76 % RMS depending on the pair. On flow
  models the general α/σ formulas above are exact and deliberately differ from ComfyUI's σ-space multistep
  formulas, and schnell's schedules use no shift (BFL) where ComfyUI uses its own shift-1.0 table.
- **Pairs that render badly by construction** (the same in ComfyUI's code with the same denoiser):
  `dpmpp_3m_sde` with `normal` (eps, v-ztsnr and schnell) and `dpmpp_2m_sde` with `normal` on schnell —
  `normal` ends with σ_min then 0, a log-SNR step many times the previous ones, and the 2nd/3rd-order SDE
  extrapolation amplifies the history; on v-ztsnr `dpmpp_3m_sde` with `karras` or `exponential`, schedules
  that spend many steps at σ in the thousands. They stay selectable (imported graphs keep working).
- **Noise**: initial noise `ctx.noise(seed, shape, start_index=0)` — one CPU `torch.Generator`, float32,
  the batch drawn in order from it; item `i` alone is reproduced by drawing and discarding `i` items first
  ([worker-protocol.md §9](worker-protocol.md)) (BFL's reference also draws on CPU); a latent with
  `batch_index` draws each item alone at its index. A run that starts at the top of the schedule
  (`start_step = 0`, `denoise = 1`, noise added) scales the noise by `√(1+σ²)` (discrete) so the model input
  has unit variance; otherwise `latent + σ·ε` (discrete) or `(1−σ)·latent + σ·ε` (flow). Ancestral noise from
  a second CPU generator seeded `seed+1` (one draw of the latent's shape per step); SDE samplers use a
  `torchsde` Brownian tree on CPU seeded from the seed over the run's σ range.
- **CFG**: `u + s·(c − u)` on the x0 estimates (the x0 map is affine with the same coefficients for both
  sides, so this equals CFG on the raw prediction), batched cond/uncond in one forward when their tensor
  shapes match (at most 4 entries per call); `cfg == 1` or no negative → single pass (FLUX dev). **CFG
  rescale** (Lin et al. 2023): rescale the guided prediction to the conditional prediction's std (per
  item), blend by φ, computed in the model's native prediction space (eps, v or velocity, via `from_x0`).
- **Conditioning entries**: multiple entries (`ConditioningCombine`) are evaluated separately and
  averaged with their weights: `extras.strength` (default 1) times `extras.mask` (resized to the latent) or
  `extras.area` (`[x, y, width, height]` in pixels, weight 1 inside); the model always sees the whole latent.
  SDXL entries carry `extras.time_ids` (default: the latent's own size, no crop); FLUX entries carry
  `extras.guidance` (default 3.5, used only when the model embeds guidance).
- **Inpaint**: with `noise_mask` (1 = repaint), every model call sees `m·x + (1−m)·noised(original, σ)` and
  returns `m·x0 + (1−m)·original`; the result is blended once more at the last σ, so the unmasked region is
  the original latent (or the original noised to σ_end with leftover noise). `noised` is `original + σ·ε`
  (discrete) or `(1−σ)·original + σ·ε` (flow) with the run's initial noise ε.
- **Advanced**: `start_step`/`end_step` slice the σ sequence; `add_noise=false` skips initial noise;
  `return_leftover_noise` returns the latent at `σ_end`, otherwise the last kept σ is set to 0 (denoise to
  the end). A deterministic single-step sampler (`euler`) chained 0→k (leftover) and k→n (no noise added)
  equals one full run bit for bit; multistep samplers restart their history at the cut.
- Previews: `ctx.step_callback(total, arch)` converts the current x0 estimate with the arch's latent→RGB map.
  The pack ships the maps in `preview_matrices.json` at the plugin root (read by the worker at init), fitted by
  `python/plugins/graft-core-nodes/dev/graft_core_dev/tools/fit_preview.py` against VAE decodes: FLUX a per-pixel linear map (16×3 plus bias, least squares);
  SDXL a convolution map (`layers`: 3×3 conv to 16 channels, SiLU, 1×1 to RGB; 643 numbers, worker-protocol.md §2)
  with its least-squares 4×3 map kept as `factors` for readers without `layers`. A per-pixel map of the four SDXL
  channels renders saturated reds brown; the 3×3 neighbourhood and one non-linearity reach them.

- Sampler extensions and `percent_to_sigma` (contract control-media.md §8): `graft_core/sampling/extensions.py` holds
  `Region`, `SampleInfo`, the `Extension` protocol and `register`; `ModelSampling.percent_to_sigma(p)` is +inf for p <= 0, 0 for
  p >= 1, otherwise the sigma at model time `1 - p` (discrete: continuous table index `(1 - p)(n - 1)`; flow: the shifted sigma at
  `t = 1 - p`).
- **Guidance methods** (`graft_core/sampling/ext/guiders/`, method details in `methods.py`'s docstring): sampler hooks on
  the model descriptor (`guider.apg`, `guider.cfg_zero_star`, `guider.tcfg`, `guider.mahiro`, `guider.fresca`, `guider.pag`,
  `guider.slg`, `guider.sag`, `guider.freeu`) and extensions from the positive entries' extras (`nag`, `perp_neg`), all
  through the guider hook after the CFG mix (`GuideStep`; `step.predict(entries, extra, x_in)` runs an extra pass), the
  network-call wrapper and the attention call site (`components/attention.py` `set_hook`: a per-thread function every
  `attention()` call goes through while a guider of the run needs it; none installed, the backend is called exactly as
  before). A "layer" is the i-th self-attention call of a forward (FLUX.1: one per block, double blocks first; UNets:
  attn1 of each transformer block). Methods that re-mix use the model's CFG scale (1 is one pass). NAG runs
  a twin row per positive row in the same network call, with the negative context and the positive's pooled vector and
  extras, and at every attention call combines the tokens whose queries are still equal in both rows (the latent
  tokens) in both rows, so the twin stays in lock-step; tokens two prompts share exactly at the same position (a common
  chat-template prefix of a causal text encoder) are combined too. SLG skips whole layers on a family that reads
  `extra["skip_layers"]` (`SamplingDefaults.uncond_skip_layers` set), else the attention of those layers adds nothing.
  Every method changes nothing until its node is in the graph.
- **Step cache** (`graft_core/sampling/ext/stepcache/`, rules in `cache.py`'s docstring): the `step_cache` sampler hook.
  fbcache (First Block Cache) runs through `patches.run_blocks` (the hook sets the `"*"` fallback runner while it is
  installed; a network's own named runner still wins): block 0 of the call's first stack runs, its residual is compared
  with the last computed call's by relative L1, and under the threshold every stack of the call adds its cached residual
  instead of running its blocks (head and tail always run; skipped blocks' `.post` points do not run). teacache wraps the
  `model_call`: each call's relative L1 input change times the rate measured between the last two computed calls
  (relative output change per relative input change, as EasyCache measures it; TeaCache's published polynomials are
  fitted to a first block's modulated input, which this site does not see, and an explicit `rescale` polynomial in the
  hook parameters restores that fixed map) accumulates over skipped calls; under the threshold the call is skipped and
  the last output reused: as its denoised estimate, turned back into the model's prediction at the new sigma, in the
  variance-exploding space (eps and v models), as the output itself for flow models. auto
  takes fbcache when the first call ran blocks through `run_blocks`, else teacache. State is per conditioning entry
  (batch slice), extra-argument set and repeat at one sigma, so CFG sides and guider passes are separate streams; a
  stored state serves only the step after its last use, and a new input shape, dtype or device, a changed or skipped
  entry or a new network (expert hand-off) computes. First call and last step always compute; no random numbers are
  drawn. Output shape different from the input (teacache) or a stack that reshapes (fbcache) is never cached. When
  the device's free memory after storing falls below max(512 MiB, twice the cache), the cache is dropped and stays off
  for the run. The log line "step cache (...): skipped N of M network calls" ends each run (teacache adds the range of its
  per-call output-change estimates).
- **Regional conditioning** (`graft_core/sampling/ext/regional/`, rules in `composite.py`'s docstring): the SDK's
  `CondEntry.mask` (pixel space), `area` (`x, y, w, h` in latent cells, or fractions with `area_unit = "fraction"`),
  `mask_strength` and `set_cond_area` live in the entry's extras (`regional`, `regional_mask`), so copies, uploads and
  worker transfers keep them; families never read them. An entry with them builds the `regional` sampler extension:
  per CFG side, a regional entry weighs mask (resized per latent frame for 5-D) x area rectangle x mask_strength x its
  own strength, an unmasked background entry weighs clamp(1 - the regional sum, 0, 1), and the weights are normalised by
  their sum (the entry-combine hook); cells no weight covers are shared by the entries whose prediction covers the whole
  latent (logged). Area and mask-bounds entries run the network on the cropped latent (the `model_call` wrapper, crops
  aligned to the family's pixel multiple, one call per crop) and are pasted back with a ramp of up to 4 cells inside
  inner edges; per-token model time, or a network that refuses a crop, runs uncropped. CFG mixes after the composite,
  so each region gets CFG against the unchanged negative side. A sampler region (tile, detection crop) cuts masks and
  areas given in the frame. Each regional entry is one more row per step (batched with equal shapes as any entry). An
  all-ones mask equals the plain entry bit for bit; nothing changes without a regional entry. Attention coupling: an
  adapter that names its token layout (`regional_attention`: SD 1.x and SDXL cross-attention, FLUX.1 text-first and
  Z-Image image-first joint attention) runs every row of a side in one call, and at each attention call over the image
  tokens the rows get the blend of their outputs under the same normalised weights (regional rows take the scene's
  pooled vector), so the regions share one picture; areas and mask bounds are then weights, not crops. A zero-strength
  regional row is left out of the calls.

### 4.5 Text encoding, prompt weighting, LoRA

- **Prompt syntax** (`conditioning/prompt.py`): `(text)` ×1.1, `(text:w)` ×w, `[text]` ÷1.1, nesting
  multiplies, `\(` `\)` `\[` `\]` escape, `BREAK` (upper case, whitespace-separated) forces a new chunk.
  Tokens are packed into 75-token chunks (+BOS/EOS = 77) per encoder; chunks encode separately and
  concatenate along the sequence; pooled output comes from the first chunk.
- **Weighting modes** (`weighting` input): `comfy` (default) — `z_w = z_empty + (z − z_empty)·w` per token;
  `a1111` — `z·w` then rescale to the unweighted mean.
- **SDXL**: CLIP-L and bigG hidden states at the configured layer (default penultimate; `ClipSetLastLayer`
  −1 = last, −2 = penultimate — the common "clip skip 2" setting equals the SDXL default), concatenated
  to 2048; pooled = bigG projected EOS; `time_ids = [orig_h, orig_w, crop_top, crop_left, target_h, target_w]`.
- **FLUX**: CLIP-L pooled (77 tokens) + T5-XXL sequence padded to `max_length` tokens: 512 for dev and
  256 for schnell, as in the reference implementation. T5 runs without an attention mask, so padding
  tokens take part and the length changes every token's encoding; the length is therefore fixed before
  encoding and never truncated at sampling. Conditioning stays family-level (`Conditioning<flux1>`), so the
  encoder cannot see the variant: `max_length = auto` is resolved by the compiler from the variant the
  conditioning reaches (`PortSpec.arch_defaults`: a `Sampler` bound to `flux1.schnell` → 256, otherwise
  512; mixed consumers → 512) and recorded in the resolved graph and manifest; an explicit 256/512 always
  wins (comparison renders against tools that pad dev to 256 set 256). `guidance` stored in the
  conditioning entry (dev only). Weight syntax applies to the CLIP part; T5 is
  given the prompt with weight markup stripped.
- **LoRA engine** (`loras/`):
  - Key mapping: SDXL kohya keys use LDM module paths (`lora_unet_input_blocks_4_1_…`). The loader
    builds an exact LDM→diffusers module map by running the diffusers UNet converter over the
    checkpoint's own key list with sentinel values and reading back where each key went; text encoder
    keys `lora_te1_*`/`lora_te2_*` map to Hugging Face CLIP module names directly. FLUX: the reference
    (BFL) → diffusers map is traced row by row from diffusers' public transformer converter
    (`convert_flux_transformer_checkpoint_to_diffusers`) run over the base file's own key list with one
    column of row codes per tensor, so fused sources (`img_attn.qkv` → `to_q/to_k/to_v`, `linear1` → q, k, v,
    `proj_mlp`) and the `norm_out` scale/shift swap give each live module its exact source rows. kohya
    names are underscored reference names; XLabs `processor.qkv_lora1/2`, `proj_lora1/2` (double) and
    `qkv_lora`, `proj_lora` (single: rows 0..9216 of `linear1`, and `linear2`) translate to reference names;
    diffusers/ai-toolkit (`transformer.*`) and reference names with PEFT suffixes map directly. Every
    adapter kind works in every layout. diffusers' private converters
    (`_convert_kohya_flux_lora_to_diffusers`, `_convert_xlabs_flux_lora_to_diffusers`) are the differential
    reference for the plain-LoRA case (same per-module deltas), not a runtime dependency.
  - Adapters: LoRA (`up @ down · α/r`), **LoCon** (conv down `[r, in, k, k]` + up `[out, r, 1, 1]`, optional
    Tucker `lora_mid`), **LoHa** (`(w1a@w1b) ⊙ (w2a@w2b) · α/r`, optional `t1/t2`), LoKr (Kronecker; `α/r`
    only when a side is factorised), full diff (`diff`, `diff_b`), DoRA magnitude (`dora_scale`, PEFT's
    `lora_magnitude_vector`) when present: `W' = m·(W + ΔW)/‖W + ΔW‖` (norm per output row for an `[out, 1]`
    magnitude, per input column for `[1, in]`), then `W + s·(W' − W)`. A group with any tensor outside its
    kind's vocabulary is reported unsupported, never merged as a plainer kind.
  - More adapters: **OFT** (LyCORIS diag-OFT / kohya: `oft_blocks [n, b, b]`, Cayley rotation of each block of b
    output rows, norm capped at `alpha · out`, optional `rescale`), **BOFT** (`oft_blocks [m, n, b, b]`, m butterfly
    stages), **GLoRA** (`W + (W·a1·a2 + b1·b2)·α/r`), **bias-only** (`diff_b` alone) and 1-D `diff` (norm weights) of
    distillation files. OFT / BOFT / GLoRA depend on the base weight: they merge, or on a side path use the
    dequantised weight; strength s interpolates the rotation (`s·R + (1 − s)·I`), so 0 is the base exactly.
  - File layouts: kohya / musubi `lora_unet_` and LyCORIS `lycoris_` (underscored), ai-toolkit `diffusion_model.` /
    `base_model.model.`, PEFT `lora_A.default`, DiffSynth (no prefix, `.default.`: style `diffsynth`, its fused QKV
    rows per-head interleaved), dot-format `.lora.down.weight`; a dotted key with no known prefix is the model's.
    `loras.vocab` holds the reference ↔ diffusers module vocabularies of Z-Image, Qwen-Image, Anima, FLUX.2, FLUX 3,
    Krea 2 and MiniMax-H3 (ported from diffusers' LoRA converters), fused ↔ split rows and reordered halves included.
  - Application: for fp16/bf16 base weights, deltas are **merged** with the originals kept by reference (a CPU
    weight gets a new tensor bound, so memory-mapped file tensors are never written; a device weight remembers the
    file tensor it came from; only a device weight with no file is copied to the CPU); on CUDA a plain LoRA merges in
    the weight's fp16/bf16. Streamed models (sequential offload) are patched per block on the accelerator as each
    block arrives (`BlockStreamer.on_upload`), resident blocks once, for as long as they stay; after a changed streaming plan
    only the blocks that moved are patched again. The factors of streamed blocks stay on the accelerator while they fit beside the
    call, else they come with their block from page-locked memory. `apply:
    bake` requantises fp8 (per-tensor scale) and int8 (per-row, ConvRot kept) weights with the sum of all changes in, seeded
    stochastic rounding once per weight whatever the number of LoRAs, one weight at a time and in place on the device (originals kept by reference as for a merge),
    resident blocks of a streamed model included (streaming blocks take the side path); originals restored on unmerge,
    and a set that fails part-way is restored before the next apply. For fp8/GGUF/NF4 base weights, adapters run as a **side path** in a
    forward hook (`y = Wx + s·B(Ax)`, conv analog), so quantised weights are never dequantised for
    merging (`apply: side_path` forces the side path on any weight; DoRA on a side path dequantises the base
    once to form its dense change). Separate model/clip strengths; any number of LoRAs stack (descriptor patch
    list order). Nodes run a model or clip only through `loras.engine.use_model(ctx, handle)` (materialise, pin,
    sync the patch set, yield the entry); a handle without patches gets the base back, bit-exactly.

### 4.6 FLUX specifics (`graft_core/flux/`)

- **Transformer weights**:
  - bf16 safetensors: meta init + `assign`.
  - fp8 (e4m3fn, e5m2): linear weights keep their fp8 storage in a cast-on-call linear
    (`loading.quant.CastLinear`, compute bf16); norm scales and biases, which common exports also store
    in fp8, are upcast once to bf16 at load. Memory ≈ 11 GiB instead of 22 GiB. diffusers'
    `apply_layerwise_casting` is not used: its name-based skip list (`norm`) also skips the AdaLN
    modulation linears (`norm1.linear`, `norm.linear`: ≈ 3.2 B parameters), which would then run in fp8
    or have to be stored in bf16 (+3 GiB), and it casts biases back to fp8 storage after every call.
  - GGUF (Q8_0, Q4_K_S, Q5_K, Q6_K, …): diffusers' `GGUFLinear` with on-the-fly dequantisation in
    torch (supported types include Q4_K, Q5_K, Q6_K, Q8_0); diffusers' optional GGUF CUDA kernels are
    downloaded from a hub and executed, so they stay off (`DIFFUSERS_GGUF_CUDA_KERNELS=false` unless the
    user sets it).
  - bf16 / fp16 safetensors: plain linears in bf16 (a bf16 transformer needs ≈ 22 GiB; when that does
    not fit the free VRAM it runs with block-level group offloading).
  - NF4 (option `quantize: nf4`): quantise `nn.Linear` weights at load into bitsandbytes 4-bit layers
    (compute bf16): our own replace loop, which works from any source storage (fp8, GGUF, bf16): each block
    linear is dequantised to bf16, quantised on the accelerator and moved back, so the transient is one layer.
- **Text encoders**: CLIP-L fp16; T5-XXL fp16, fp8 or GGUF, all computing in bf16 (fp16 compute
  overflows in T5 v1.1). transformers can read a T5 GGUF but dequantises everything at load, so we build
  `T5EncoderModel` from the vendored config and swap its `nn.Linear` layers for the same GGUF linear
  used for the transformer (GGUF) or the cast-on-call linear (fp16, fp8), keeping weights in the
  file's format (key map below). transformers' gated FFN casts its activations to `wo`'s weight dtype
  before `wo`; with fp8 or GGUF storage that destroys them, so the loader swaps the FFN class for one
  without that cast (same computation). `device: auto | gpu | cpu` — `auto` streams the encoders on the accelerator
  (partial residency, python-sdk.md "Weight streaming") when they do not fit the memory free now, `cpu` keeps them off it;
  encoding results are cached, so a fixed prompt never re-encodes.

- **T5 GGUF key map.** llama.cpp-style T5 GGUF files use llama.cpp tensor names, not Hugging Face
  `T5EncoderModel` names. The loader renames every tensor with this table before swapping in GGUF linears
  (`N` = block index 0–23; GGUF dims are stored innermost-first, so shapes are reversed to torch order):

  | GGUF tensor | `T5EncoderModel` parameter |
  |---|---|
  | `token_embd.weight` | `shared.weight` (tied: `encoder.embed_tokens.weight`) |
  | `enc.blk.N.attn_norm.weight` | `encoder.block.N.layer.0.layer_norm.weight` |
  | `enc.blk.N.attn_q.weight` | `encoder.block.N.layer.0.SelfAttention.q.weight` |
  | `enc.blk.N.attn_k.weight` | `encoder.block.N.layer.0.SelfAttention.k.weight` |
  | `enc.blk.N.attn_v.weight` | `encoder.block.N.layer.0.SelfAttention.v.weight` |
  | `enc.blk.N.attn_o.weight` | `encoder.block.N.layer.0.SelfAttention.o.weight` |
  | `enc.blk.0.attn_rel_b.weight` | `encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight` (block 0 only; extra copies in other blocks are ignored and reported) |
  | `enc.blk.N.ffn_norm.weight` | `encoder.block.N.layer.1.layer_norm.weight` |
  | `enc.blk.N.ffn_gate.weight` | `encoder.block.N.layer.1.DenseReluDense.wi_0.weight` |
  | `enc.blk.N.ffn_up.weight` | `encoder.block.N.layer.1.DenseReluDense.wi_1.weight` |
  | `enc.blk.N.ffn_down.weight` | `encoder.block.N.layer.1.DenseReluDense.wo.weight` |
  | `enc.output_norm.weight` | `encoder.final_layer_norm.weight` |

  Decoder tensors (`dec.*`) and GGUF tokenizer metadata are ignored (the vendored sentencepiece tokenizer
  is used). Norms and the relative bias stay unquantised (fp32/fp16); quantised 2-D weights become GGUF
  linears; a quantised `token_embd` is dequantised once to bf16. Loading fails loudly listing every GGUF
  tensor without a target and every encoder parameter left unfilled; zero of each is required.
- **Memory modes** for 8–16 GB cards: `model_offload` (whole module moved on `use`), `sequential_offload`
  (weight streaming with partial residency: as many transformer blocks resident as fit, the others copied in through a
  pinned ring and a copy stream while earlier blocks run; python-sdk.md "Weight streaming"), encoders streamed the same
  way when they do not fit. Per-model override: `LoadFluxModel.memory_mode` (`auto` follows the worker). NF4 is
  our own replace loop (bitsandbytes `Linear4bit`, quantised one layer at a time on the accelerator, the block linears
  only); its quantisation state cannot follow streaming, so `sequential_offload` runs as `model_offload`
  for NF4 models (logged). GGUF blocks stream packed and are dequantised in the layer's forward.
  After a sequential use the host's pinned-memory cache is emptied (the diffusers hooks pin a copy of the model).
  `LoadFluxTextEncoders.device = auto` runs the encoders on the CPU when their weights exceed half the card or do not
  fit the accelerator memory free at the time (another program may hold part of the card).
- **img2img**: VAEEncode → Sampler(denoise < 1) — the σ sequence starts at the shifted σ for that denoise.
  **Masked inpaint**: SetLatentNoiseMask + the same per-step blending as §4.4 below.

### 4.7 Image, mask and detail implementations

- Resampling: Lanczos via Pillow per frame on CPU (exact Lanczos), bicubic/bilinear/area/nearest via
  `torch.nn.functional.interpolate` on device.
- `UpscaleWithModel`: spandrel `ModelLoader().load_from_file()` → `ImageModelDescriptor` (scale,
  size requirements, tiling hints); tiled inference with overlap and feathered blending; fp16
  when supported.
- `ApplyLUT`: `.cube` parser (`LUT_3D_SIZE`, `DOMAIN_MIN/MAX`, 1D LUTs), trilinear lookup via `grid_sample`
  on a 3-D texture, strength blend.
- `ColorAdjust`: exposure, brightness, contrast, saturation, gamma, hue, temperature/tint, sharpness (a mix
  with a 3x3 smoothed copy), and an optional RGB/master curve (Curve widget value = control points, evaluated as a monotone cubic).
- Detection (detect plugin): ultralytics `YOLO(path)`, boxes/scores/labels and segmentation masks;
  SAM: `segment_anything` `sam_model_registry[variant](checkpoint)` + `SamPredictor` box prompts.
- Crop-to-mask: bbox of the mask (+padding, square-ish expansion, clamped), resized so the long side is
  `target_side` (multiple of 8/16 per arch), returns the crop, its mask and a `graft.core.crop` opaque
  (source rect, scale, original size). Stitch: inverse resize, feathered mask, composite onto the base.
  As built: the crop is the mask's bounding box over the batch plus `padding`, widened to a square about its
  centre and shifted inside the image; it is resized (Lanczos down, bicubic up) to `target_side` on the long side with
  each side rounded to `multiple_of`. Stitch resizes the processed crop back to the region, feathers the (resized)
  mask with a Gaussian and blends per pixel. The `graft.core.crop` fields are `x, y, width, height` (source rectangle),
  `out_width, out_height` (the crop's size after the resize) and `image_width, image_height`; the sampler's `region`
  input reads `Region(x, y, width, height, image_width, image_height)` from them.
- Detector and SAM loading (`graft_detect.safe_load`): plain state dicts (SAM) load with `weights_only=True`.
  Ultralytics detector files pickle whole networks, which that mode refuses, so they load through a restricted
  unpickler: only the network layer classes of torch.nn and ultralytics.nn, the tensor rebuild helpers, plain containers
  and (for old files) `getattr(<ultralytics class>, "forward")` are accepted; a file that needs anything else is refused
  with a message that names it. Every other pickled model file goes through one reader, `graft_core.loading.pickled`:
  tensors, plain containers and plain numbers, anything else refused. Inference is ours (letterbox,
  forward, NMS, mask protos) on the loaded network, no `YOLO(path)`; boxes and masks match ultralytics' own predictor
  within a pixel on its sample image.
- FaceDetailer (`subgraphs/face_detailer.graft.json` of `graft.detect`): an ordinary graph whose interface holds
  the ports (`image, model, positive, negative, vae, detector, sam, seed, steps, cfg, sampler, scheduler, denoise,
  padding, target_side, feather, grow, threshold`, bound to the inner nodes) and outputs `image` and `mask` (the SAM
  face mask). Everything from `MaskGrow` to `VAEDecode` is implicitly mapped over the face list. `sam` and
  `negative` have no constant and are optional on the inner nodes.
- Tiled upscale: grid of tiles over the upscaled image with `tile_padding` context; each tile is
  VAE-encoded, sampled at `denoise`, decoded and blended with a `mask_blur` feather; seam fix modes
  `none`, `band` (re-sample bands along seams), `half_tile` (offset grid), `half_tile_intersections`;
  progress counts tiles × steps; one node, one worker call (no per-tile graph overhead).
  As built: the grid splits each side into `ceil(side / tile)` near-equal spans (no sliver at the end); a tile
  is re-rendered with `tile_padding` pixels of context (reflect-padded to a multiple of 8 for the VAE), encoded with
  the VAE's distribution mean, sampled with seed + k for the k-th tile of the run, decoded and pasted with a
  Gaussian-feathered mask (feather = `mask_blur`, capped at the padding; sides on the image border stay full).
  Later crops read the running result, so neighbouring tiles agree. Seam passes: `band` = a `seam_fix_width` strip
  along every tile seam (per tile row / column), rendered in a crop at least as large as a tile with everything
  around the strip and its padding held (noise mask), and pasted as the strip alone, `half_tile` = tile-sized rectangles centred on every vertical and
  horizontal seam, `half_tile_intersections` = those plus a tile on every crossing; every seam pass fades out from
  the seam to its edges. They run at `seam_fix_denoise`
  with `seam_fix_padding` of context. An `upscale_model` runs first (512 px tiles, 32 overlap), then Lanczos to the
  exact size. `vae` is resolved through the model manager and its module must be a diffusers `AutoencoderKL`.
- Upscale-model inference: overlapping tiles blended with linear ramps across the overlap; half precision on the
  accelerator when the architecture supports it; an out-of-memory error halves the tile (down to 64) and retries.
  The opaque value is the plain state dict (it crosses processes as a tensor bundle; the network is built, and kept
  by the model manager, on first use). Files are read weights-only (`weights_only=True`, safetensors).

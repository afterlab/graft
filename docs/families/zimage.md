# Z-Image

Z-Image Turbo and Z-Image Base (Tongyi-MAI, Apache-2.0): a 6B single-stream DiT (30 joint blocks, 3840 wide, 30 heads of 128, QK
norm, SwiGLU 10240, sandwich norms; two modulated refiner blocks over the image tokens and two plain ones over the caption; 3-axis
RoPE, theta 256), conditioned on Qwen3-4B, decoded by the FLUX.1 autoencoder. Turbo is distilled for about 8 network calls at
CFG 1 (one pass per step); Base is the undistilled model (CFG, more steps, the usual starting point for fine-tunes and LoRA training).

## Files

| Role | Where | Notes |
|---|---|---|
| Diffusion model | `diffusion_models/` | single files in the original layout (bf16, fp8, int8 / ConvRot, nvfp4 safetensors; GGUF `lumina2` of any type), optionally under `model.diffusion_model.`; files in diffusers naming are converted on load (plain weights only). Detected as `zimage` by its pad tokens, 128-wide head norms and 30 layers |
| Text encoder | `text_encoders/` | Qwen3-4B (`qwen3_4b`; bf16, fp8 or a quantised layout), loaded with **Load text encoder**, family `zimage`; only the first 35 of its 36 layers are built (the recipe reads the second-to-last hidden state) |
| VAE | `vae/` | the FLUX.1 autoencoder: the `ae.safetensors` shipped with Z-Image Turbo is byte-identical to the FLUX.1 one (same SHA-256). Set Load VAE's `family` to `zimage` |
| LoRA | `loras/` | PEFT / diffusers / ai-toolkit names (`[diffusion_model.]layers.N.attention.to_q`, `to_k`, `to_v`, `to_out.0`, `feed_forward.w1`; split q/k/v land in their rows of the fused `qkv`), kohya `lora_unet_layers_N_attention_to_q` / `..._qkv`; LoCon, LoHa, LoKr and DoRA through the shared LoRA engine (DoRA not on the split q/k/v names) |

Turbo and Base files have identical shapes. **Load Z-Image model**'s `variant` input (auto) reads the file name: a name with `turbo`
(or `distill`) is Turbo, a name with `base` or an official Base name (`z_image_bf16`, `z_image_int8_convrot`, `z-image-Q4_K_M`) is
Base, anything else (most community fine-tunes) is Turbo; set the input to override.

## Nodes

- **Load Z-Image model** outputs `Model<zimage>`, keeping the file's storage (quantised linears as quantised modules, GGUF blocks
  dequantised per call, fp8 cast per call); `weight_dtype` re-stores plain weights as bf16 or scaled fp8. Advanced:
  `cfg_normalization` (cap the guided prediction's norm at k times the conditional one's, 0 = off) and `cfg_truncation` (stop CFG
  once 1 - sigma exceeds it, 1 = never), the reference pipeline's Base options.
- **Text encode (Z-Image)**: the Qwen3 chat template with thinking on, the second-to-last layer, at most 512 tokens, padding removed
  (one sequence per prompt, as `ZImagePipeline.encode_prompt`). English and Chinese prompts; text to render goes in quotes.
- **Empty latent** (`arch: zimage`, 16 channels, sides multiples of 16), **Sampler**, **VAE encode / decode**, **Load LoRA**,
  **Upscale latent** are the shared nodes.

## Defaults and behaviour

- Rectified flow with the release's static sigma shift (sigma = s t / (1 + (s - 1) t)): s = 3 for Turbo, 6 for Base. The model
  descriptor carries it, so no Set flow shift node is needed (one still overrides it).
- CFG counts as on every other model, u + s (c - u): **CFG 1** is one pass per step (Turbo); Base runs CFG 4-6 with a negative prompt.
  The model card and diffusers write guidance g as c + g (c - u), so **CFG is their `guidance_scale` + 1**: their 0 is CFG 1, their 4 is
  CFG 5. ComfyUI's CFG is the same number as Graft's.
- Starting values: Turbo 1024x1024, 9 steps, CFG 1, `euler`, `simple`; Base 30 steps (28-50), CFG 5.
- The alphas of 0.1.0 used the card's number. Their workflows are converted when they open, with the same pictures; where the CFG comes over
  a wire, the workflow keeps the loader it was saved with, **Load Z-Image model (older CFG scale)**.
- The network is ours (`families/zimage/network.py`), equal bit for bit to diffusers' `ZImageTransformer2DModel` in fp32 and bf16 on
  tiny weights; attention goes through the shared call site and the block loops through `patches.run_blocks` (hook points
  `zimage.noise_refiner.block.<i>.post`, `zimage.context_refiner.block.<i>.post`, `zimage.pre_layers`, `zimage.layers.block.<i>.post`).
- Image to image is Load image, Scale image (one megapixel, multiple of 16), VAE encode and a Sampler at denoise below 1; hires fix is
  Upscale latent and a second Sampler. Templates: Z-Image Turbo text to image, Z-Image Base text to image, image to image, hires fix,
  tiled upscale.
  Examples: `examples/zimage-turbo.graft`, `examples/zimage-turbo-lora.graft`.

## Limits

No inpainting graphs. Z-Image Omni and Z-Image Edit (SigLIP image inputs) are not released as files and are refused with their reason.
LoRA patches on the Qwen3 text encoder are not mapped.

## Measured for 0.1.0

Turbo in int8, the text encoder in bf16. Z-Image Base was not run with its own weights. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [Z-Image Turbo hires fix](../../assets/templates/zimage-hires-fix.graft) | 1536x1536 | 26 s (21 s) | 19.9 GB | – | – |
| [Z-Image Turbo image to image](../../assets/templates/zimage-img2img.graft) | 992x992 | 9.9 s (5.4 s) | 16.3 GB | – | – |
| [Z-Image Turbo text to image](../../assets/templates/zimage-turbo.graft) | 1024x1024 | 8.7 s (5.8 s)\* | 9.2 GB | 13 s, 9.2 GB\* | 8.5 s, 7.3 GB, 65 dB\* |
| [Z-Image Turbo tiled upscale](../../assets/templates/zimage-tiled-upscale.graft) | 1536x1536 | 20 s\* | 8.5 GB | – | – |
| [Z-Image Turbo canny ControlNet](../../examples/zimage-turbo-fun-controlnet.graft) | 1024x1024 | 12 s (6.5 s) | 18.4 GB | – | – |
| [Z-Image Turbo regional prompts, one area](../../examples/regional-zimage-area.graft) | 1024x1024 | 20 s (13 s) | 15.4 GB | – | – |
| [Z-Image Turbo text to image at 2048x2048 with DyPE](../../examples/zimage-turbo-dype-2048.graft) | 2048x2048 | 68 s (62 s)\* | 17.4 GB | – | – |
| [Z-Image Turbo text to image with a LoRA](../../examples/zimage-turbo-lora.graft) | 1024x1024 | 9.9 s (6.4 s)\* | 9.4 GB | – | – |
| [Z-Image Turbo text to image with a negative prompt (NAG)](../../examples/zimage-turbo-nag.graft) | 1024x1024 | 20 s (13 s)\* | 15.4 GB | – | – |
| [Z-Image Turbo text to image, fixed seed](../../examples/zimage-turbo.graft) | 1024x1024 | 7.6 s (5.7 s)\* | 7.3 GB | 7.4 s, 7.2 GB\* | 8.5 s, 7.3 GB, 65 dB\* |

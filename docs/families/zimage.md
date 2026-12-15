# Z-Image

Z-Image Turbo and Z-Image Base (Tongyi-MAI, Apache-2.0): a 6B single-stream DiT (30 joint blocks, 3840 wide, 30 heads of 128, QK
norm, SwiGLU 10240, sandwich norms; two modulated refiner blocks over the image tokens and two plain ones over the caption; 3-axis
RoPE, theta 256), conditioned on Qwen3-4B, decoded by the FLUX.1 autoencoder. Turbo is distilled for about 8 network calls without
CFG; Base is the undistilled model (CFG, more steps, the usual starting point for fine-tunes and LoRA training).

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
- Guidance is condition-anchored, c + s (c - u), as the reference pipeline computes it: **CFG 0** is one pass per step (Turbo); Base
  runs CFG 3-5 with a negative prompt.
- Starting values: Turbo 1024x1024, 9 steps, CFG 0, `euler`, `simple`; Base 30 steps (28-50), CFG 4.
- The network is ours (`families/zimage/network.py`), equal bit for bit to diffusers' `ZImageTransformer2DModel` in fp32 and bf16 on
  tiny weights; attention goes through the shared call site and the block loops through `patches.run_blocks` (hook points
  `zimage.noise_refiner.block.<i>.post`, `zimage.context_refiner.block.<i>.post`, `zimage.pre_layers`, `zimage.layers.block.<i>.post`).
- Image to image is Load image, Scale image (one megapixel, multiple of 16), VAE encode and a Sampler at denoise below 1; hires fix is
  Upscale latent and a second Sampler. Templates: Z-Image Turbo text to image, Z-Image Base text to image, image to image, hires fix,
  tiled upscale.
  Examples: `examples/zimage-turbo.graft`, `examples/zimage-turbo-lora.graft`.

## Limits

No inpainting graphs. Z-Image Omni and Z-Image Edit (SigLIP image inputs) are not released as files and are refused with their reason.
LoRA patches on the Qwen3 text encoder are not mapped. ComfyUI's UNETLoader maps to the FLUX loader: an imported ComfyUI Z-Image
workflow needs **Load Z-Image model** in its place.

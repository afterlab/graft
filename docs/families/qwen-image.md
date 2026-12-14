# Qwen-Image

Qwen-Image and Qwen-Image 2512 (20B): a 60-block dual-stream MMDiT (width 3072, 24 heads of 128) over the 16-channel
Wan 2.1 / Qwen-Image latent at 1/8 of the image size, packed 2x2 into tokens, conditioned by Qwen2.5-VL-7B. The network is
diffusers' `QwenImageTransformer2DModel` (Apache-2.0) with its attention and block loop on Graft's shared call sites, so
the file's names are the live names.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | bare names (diffusers, the GGUF releases) or a `model.diffusion_model.` / `diffusion_model.` / `transformer.` prefix: bf16, fp8, mixed fp8 (`comfy_quant`), scaled fp8 and the other quantised formats stay as stored; GGUF (`Q4_K_M` and others, mixed block types) stays GGUF. Detected as `qwen_image` by `txt_norm.weight` and the per-block `txt_mod` |
| Text encoder | `text_encoders/` | a Qwen2.5-VL-7B file (any layout and storage Load text encoder reads, e.g. scaled fp8); subtype `qwen25vl_7b` |
| VAE | `vae/` | the Wan 2.1 / Qwen-Image VAE |
| LoRA | `loras/` | the network's own module names, bare (the Lightning LoRAs), with a `diffusion_model.` / `transformer.` prefix or PEFT's wrapper, or kohya-style `lora_unet_` underscored; `lora_down` / `lora_up` / `alpha`, PEFT `lora_A` / `lora_B`, LyCORIS and `.diff` tensors. The Lightning 8-step LoRA maps all 720 adapters |

## Nodes

- **Load Qwen-Image model** (`LoadQwenImage`): the transformer. `variant` (auto / base / 2512) only names the model; `budget_gb`
  (advanced, 0 = no cap) keeps that many GB of the model on the card and streams the rest block by block.
- **Load text encoder** with `family: qwen_image`, **Load VAE** (auto detects the Qwen-Image VAE).
- **Text encode (Qwen-Image)**: the release's template and system turn, the last hidden state (after the final norm), the
  template's first 34 tokens dropped, at most 1024 prompt tokens, each prompt at its own length; an empty prompt is a single
  space. Plain text: weight markup is removed.
- **Empty latent** (`arch: qwen_image`, sides multiples of 16), **Sampler**, **Upscale latent**, **VAE encode / decode**, **Load
  LoRA** and **Set flow shift** are the shared nodes.

## Defaults and behaviour

- Flow matching: 50 steps of `simple` with the release's exponential shift (0.5 at 256 tokens to 0.9 at 8192) stretched to a last
  sigma of 0.02, true CFG 4 (the guided prediction rescaled per packed token to the conditional one's norm). Wire a negative
  prompt; CFG 1 runs one pass per step.
- Prompts of different lengths share a call padded and masked; the text positions start after the image's, so padding moves
  nothing.
- Lightning LoRAs (8 or 4 steps): strength 1, CFG 1, the step count of the LoRA and **Set flow shift** fixed at mu = ln 3 (1.0986),
  as their published scheduler config. Example: `examples/qwen-image-lightning.graft`.
- A Q4 GGUF (13.3 GB) with CFG does not fit a 24 GB card whole: `budget_gb` 12 keeps most of it resident (example:
  `examples/qwen-image.graft`).
- Image to image is Load image, VAE encode, Sampler at denoise below 1; hires fix is Upscale latent and a second Sampler. Templates:
  Qwen-Image text to image, image to image, hires fix.
- Patch points for model patches (control): `qwen_image.pre_blocks`, `qwen_image.blocks` (one point after each block) and
  `qwen_image.post_blocks`.
- No watermark: the reference pipeline applies none.

## Limits

- Text to image only: the edit and layered releases share the file layout and are detected as `qwen_image`, but their condition
  images come with the edit nodes.
- LoRA files get no arch from the built-in LoRA rule, so a LoRA picker is not filled automatically: pick the file.
- No inpainting.

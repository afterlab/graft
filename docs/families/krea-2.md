# Krea 2

Krea 2 Raw and its few-step Turbo distillation: a 28-block single-stream MMDiT (width 6144, 48 query heads and 12
key/value heads of 128, gated attention, SwiGLU 16384) over the 16-channel Qwen-Image latent packed 2x2, conditioned by
12 hidden states of Qwen3-VL-4B that a small text-fusion transformer collapses, decoded by the Qwen-Image VAE. Ported from
diffusers (Apache-2.0) with the original krea-ai/krea-2 parameter names, which the released files and LoRAs use.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | the single-file release (original names, bare or with a `model.diffusion_model.` prefix): bf16, scaled fp8 (Turbo), int8 / ConvRot int8 (`comfy_quant`, Raw) and the other quantised formats stay as stored; diffusers-layout files (`transformer_blocks.N.attn.to_q`) are renamed at load. Detected as `krea2` by `txtfusion.projector.weight` |
| Text encoder | `text_encoders/` | a Qwen3-VL-4B file (any layout and storage Load text encoder reads, e.g. ConvRot int8); subtype `qwen3vl_4b`; 35 of its 36 layers are built |
| VAE | `vae/` | the Qwen-Image VAE (Wan 2.1 layout, 16 channels); Load VAE with `family: krea2` |
| LoRA | `loras/` | the original names with the `diffusion_model.` prefix (the published Turbo LoRA, ComfyUI) or ai-toolkit's `base_model.model.`: `lora_down` / `lora_up` / `alpha` (also with a `diff_b` bias delta), PEFT `lora_A` / `lora_B`, LyCORIS and full diffs |

## Nodes

- **Load Krea 2 model** (`LoadKrea2`): the transformer; `variant` auto (Turbo when the file name says so) / turbo / raw sets
  the schedule.
- **Load text encoder** with `family: krea2`, **Load VAE** with `family: krea2` (the Qwen-Image VAE file is shared with
  Qwen-Image; the family input binds it to Krea 2 latents).
- **Text encode (Krea 2)**: the release's template (system prefix "Describe the image by detailing the color, shape, size,
  texture, quantity, text, spatial relationships of the objects and background:"), the prompt padded to a fixed block with the
  assistant suffix after the padding, positions counting only real tokens, hidden states 2, 5, ..., 35 stacked per token, the
  34 prefix tokens dropped; up to 507 prompt tokens. Plain text: weight markup is removed.
- **Empty latent** (`arch: krea2`, sides multiples of 16), **Sampler**, **Upscale latent**, **VAE encode / decode**, **Load
  LoRA** are the shared nodes.

## Defaults and behaviour

- Flow matching with cond-anchored guidance: the velocity is `c + s (c - u)` (the Sampler's CFG is `s`; 0 runs one pass).
- Turbo: a fixed shift (mu 1.15) at every size, 8 steps, guidance 0.
- Raw: the resolution-aware exponential shift (mu from 0.5 at 256 image tokens to 1.15 at 6400). The model card and diffusers'
  documentation disagree on the settings: the shipped default is the card's (52 steps, guidance 3.5, template **Krea 2 Raw text
  to image**); diffusers' 28 steps with guidance 4.5 is the preset template **Krea 2 Raw text to image (28 steps)**.
- The transformer masks padded text keys and reads no padded lane back, so the conditioning keeps only the real tokens (the
  same values without the masked keys); prompts of different lengths share a call padded and masked.
- Image to image is Load image, VAE encode, Sampler at denoise below 1; hires fix is Upscale latent and a second Sampler.
  Templates: Krea 2 Turbo text to image, Krea 2 Raw text to image, Krea 2 Raw text to image (28 steps), Krea 2 image to image,
  Krea 2 hires fix, Krea 2 tiled upscale. Examples: `examples/krea-2-turbo.graft`, `examples/krea-2-raw-turbo-lora.graft`.
- No watermark: the reference pipeline applies none.

## Limits

- Text to image only: reference images (Krea 2 editing) come with their own nodes.
- Krea 2 LoRA files are not yet given an architecture by the model registry (it marks them unsupported), so the LoRA picker
  and pattern slots (`*krea2*`) do not offer them yet; the mapping onto the network is in place (the published Turbo LoRA maps
  all of its adapters).
- diffusers-named LoRA tensors (`transformer.transformer_blocks.N.attn.to_q`) do not map.
- No fitted latent preview map: the live preview uses the worker's 16-channel fallback.
- No inpainting.

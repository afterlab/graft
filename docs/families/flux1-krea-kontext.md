# FLUX.1 Krea dev and Kontext dev

Both have exactly the shapes of FLUX.1 dev (19 double and 38 single blocks, a 64-wide `img_in`, `guidance_in`), so they load through the
same nodes as FLUX.1 dev (bf16 / fp8 safetensors or any GGUF, optional NF4). Kontext does not widen `img_in`: it appends reference tokens to
the sequence instead of channels to the input.

## Files

| Role | Where | Notes |
|---|---|---|
| Krea dev transformer | `diffusion_models/` | detected as `flux1.krea` when the file name says "krea" |
| Kontext dev transformer | `diffusion_models/` | detected as `flux1.kontext` when the file name says "kontext" (Kontext wins when both words appear) |
| Text encoders, autoencoder | as FLUX.1 dev | CLIP-L, T5-XXL, `ae` |
| LoRA | `loras/` | the FLUX.1 formats; fal Kontext LoRAs (a PEFT `base_model.model.` wrapper over the reference names such as `double_blocks.0.img_attn.qkv`) load through the same index |

A header cannot tell these files from FLUX.1 dev, so a renamed file is detected as dev; the shapes and the results are the same, only the
guidance default differs. A `flux1.dev` slot also takes a Krea file.

## Nodes

- Krea dev: **Load diffusion model**, **Text encode (FLUX)** with guidance 4.5, the shared **Sampler** (28 Euler steps on the simple scheduler,
  dynamic flow shift).
- Kontext dev: **Scale image for Kontext** (the training resolution closest to the picture's aspect ratio), **VAE encode**, **Kontext
  reference** (puts the encoded picture on the conditioning), guidance 2.5. The sampler's starting latent is the encoded picture (it fixes the
  output size; denoise 1 replaces it with noise). Reference tokens carry the ids `(1, row, col)`; only the target tokens are read back.

## Behaviour

- The FLUX.1 transformer's attention goes through `components/attention.py` and its double- and single-block loops through
  `patches.run_blocks` (hook points `flux1.double`, `flux1.single`). With no backend or patch attached the output is bit-identical to
  diffusers' own forward.
- Templates: FLUX.1 Krea dev text to image, FLUX.1 dev image to image, FLUX.1 dev hires fix, FLUX.1 dev tiled upscale,
  FLUX.1 Kontext dev edit a picture. Examples: `flux-krea-dev`,
  `flux-kontext-edit`, `flux-speed-lora`.

## Limits

Single reference image per Kontext edit (multi-reference is not wired). No Kontext inpainting. A ControlNet residual list is not extended over
the reference tokens.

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

- Krea dev: **Load FLUX.1 model**, **Text encode (FLUX.1)** with guidance 4.5, the shared **Sampler** (28 Euler steps on the simple scheduler,
  dynamic flow shift).
- Kontext dev: **Scale image for FLUX.1 Kontext** (the training resolution closest to the picture's aspect ratio), **VAE encode**, **Kontext
  reference** (puts the encoded picture on the conditioning), guidance 2.5. The sampler's starting latent is the encoded picture (it fixes the
  output size; denoise 1 replaces it with noise). Reference tokens carry the ids `(1, row, col)`; only the target tokens are read back.

## Behaviour

- The FLUX.1 transformer's attention goes through `components/attention.py` and its double- and single-block loops through
  `patches.run_blocks` (hook points `flux1.double`, `flux1.single`). With no backend or patch attached the output is bit-identical to
  diffusers' own forward.
- Templates: FLUX.1 Krea dev text to image, FLUX.1 dev image to image, FLUX.1 dev hires fix, FLUX.1 dev tiled upscale,
  FLUX.1 Kontext dev edit a picture. Examples: `flux-krea-dev`,
  `flux-kontext-edit`, `flux-speed-lora`.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: in a FLUX.1 Kontext workflow one picture goes through Kontext's scaling and the VAE into **FLUX.1 Kontext reference**, called `image 1`. Plain FLUX.1 reads words only and gets the asset's description. In a Krea 2 edit workflow up to two pictures go to the encoder and to the reference nodes (`image 1`, `image 2`).

## Limits

The words "film grain" in a prompt make FLUX.1 draw the dark edge of a film scan at the left and right of the picture: leave them out.

Single reference image per Kontext edit (multi-reference is not wired). No Kontext inpainting. A ControlNet residual list is not extended over
the reference tokens.

## Measured for 0.1.0

FLUX.1 dev and schnell as fp8 files, Krea dev and Kontext dev as Q4_K_M GGUF, T5-XXL in fp16 or fp8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [FLUX.1 Kontext dev edit a picture](../../assets/templates/flux-kontext-edit.graft) | 1024x1024 | 58 s (48 s)\* | 9.9 GB | – | – |
| [FLUX.1 Krea dev text to image](../../assets/templates/flux-krea-dev.graft) | 1024x1024 | 33 s (28 s) | 16.7 GB | – | – |
| [FLUX.1 dev face detailer](../../assets/templates/flux-face-detailer.graft) | 1024x1024 | 32 s (28 s)\* | 14.6 GB | – | – |
| [FLUX.1 dev hires fix](../../assets/templates/flux-hires-fix.graft) | 1152x1152 | 32 s (28 s)\* | 12.3 GB | – | – |
| [FLUX.1 dev image to image](../../assets/templates/flux-img2img.graft) | 992x992 | 36 s (15 s)\* | 12.4 GB | – | – |
| [FLUX.1 dev text to image](../../assets/templates/flux-dev.graft) | 1024x1024 | 25 s (15 s)\* | 14.5 GB | 26 s, 8.3 GB\* | 23 s, 5.8 GB\* |
| [FLUX.1 dev tiled upscale](../../assets/templates/flux-tiled-upscale.graft) | 1536x1536 | 42 s\* | 13.9 GB | – | – |
| [FLUX.1 schnell text to image](../../assets/templates/flux-schnell.graft) | 1024x1024 | 40 s (2.4 s)\* | 12.2 GB | – | – |
| [FLUX.1 Kontext dev edit a picture, fixed seed](../../examples/flux-kontext-edit.graft) | 1024x1024 | 51 s (48 s)\* | 8.2 GB | – | – |
| [FLUX.1 Krea dev text to image, fixed seed](../../examples/flux-krea-dev.graft) | 1024x1024 | 30 s (28 s)\* | 9.9 GB | – | – |
| [FLUX.1 dev PuLID, keep a face](../../examples/flux-pulid.graft) | 1024x1024 | 32 s (26 s)\* | 16.7 GB | – | – |
| [FLUX.1 dev Redux, variations of a picture](../../examples/flux-redux-variation.graft) | 1024x1024 | 25 s (15 s)\* | 13.2 GB | – | – |
| [FLUX.1 dev inpaint](../../examples/flux-inpaint.graft) | 768x768 | 14 s (8.9 s) | 12.1 GB | – | – |
| [FLUX.1 dev text to image with a speed LoRA](../../examples/flux-speed-lora.graft) | 1024x1024 | 32 s (5.6 s)\* | 15.3 GB | – | – |
| [FLUX.1 dev with a chosen attention backend](../../examples/flux-dev-attention-backends.graft) | 1024x1024 | 21 s (13 s) | 12.2 GB | – | – |
| [FLUX.1 dev with a step cache](../../examples/flux-dev-step-cache.graft) | 1024x1024 | 12 s (8.7 s)\* | 14.5 GB | – | – |
| [FLUX.1 dev with compiled blocks](../../examples/flux-dev-compile-blocks.graft) | 1024x1024 | 30 s (11 s)\* | 14.5 GB | – | – |
| [FLUX.1 schnell regional prompts, two characters](../../examples/regional-flux-schnell.graft) | 1024x1024 | 14 s (7.1 s) | 14.5 GB | – | – |
| [FLUX.1 schnell text to image for small cards](../../examples/flux-schnell-fp8-offload.graft) | 1024x1024 | 13 s (2.4 s) | 12.2 GB | – | – |

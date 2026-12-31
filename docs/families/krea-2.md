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

- **Load Krea 2 model** (`LoadKrea2Model`): the transformer; `variant` auto (Turbo when the file name says so) / turbo / raw sets
  the schedule.
- **Load text encoder** with `family: krea2`, **Load VAE** with `family: krea2` (the Qwen-Image VAE file is shared with
  Qwen-Image; the family input binds it to Krea 2 latents).
- **Text encode (Krea 2)**: the release's template (system prefix "Describe the image by detailing the color, shape, size,
  texture, quantity, text, spatial relationships of the objects and background:"), the prompt padded to a fixed block with the
  assistant suffix after the padding, positions counting only real tokens, hidden states 2, 5, ..., 35 stacked per token, the
  34 prefix tokens dropped; up to 507 prompt tokens. Plain text: weight markup is removed.
- **Text encode (Krea 2 edit)** (`TextEncodeKrea2Edit`) and **Krea 2 edit reference** (`Krea2EditReference`): reference
  editing, below.
- **Empty latent** (`arch: krea2`, sides multiples of 16), **Sampler**, **Upscale latent**, **VAE encode / decode**, **Load
  LoRA** are the shared nodes.

## Defaults and behaviour

- Flow matching; CFG counts as on every other model, `u + s (c - u)`, and CFG 1 runs one pass. Krea and diffusers write guidance g as
  `c + g (c - u)`, so **CFG is their guidance + 1**: their 0 is CFG 1, their 3.5 is CFG 4.5. ComfyUI's CFG is the same number as Graft's.
- Turbo: a fixed shift (mu 1.15) at every size, 8 steps, CFG 1.
- Raw: the resolution-aware exponential shift (mu from 0.5 at 256 image tokens to 1.15 at 6400). The model card and diffusers'
  documentation disagree on the settings: the shipped default is the card's (52 steps, guidance 3.5: CFG 4.5, template **Krea 2 Raw
  text to image, 52 steps**); diffusers' 28 steps with guidance 4.5 (CFG 5.5) is the preset template **Krea 2 Raw text to image, 28 steps**.
- The transformer masks padded text keys and reads no padded lane back, so the conditioning keeps only the real tokens (the
  same values without the masked keys); prompts of different lengths share a call padded and masked.
- Image to image is Load image, VAE encode, Sampler at denoise below 1; hires fix is Upscale latent and a second Sampler.
  Templates: Krea 2 Turbo text to image, image to image, hires fix and tiled upscale; Krea 2 Raw text to image, 52 steps,
  and Krea 2 Raw text to image, 28 steps. Examples: `examples/krea-2-turbo.graft`, `examples/krea-2-raw-turbo-lora.graft`.
- The alphas of 0.1.0 used Krea's number. Their workflows are converted when they open, with the same pictures; where the CFG comes over a
  wire, the workflow keeps the loader it was saved with, **Load Krea 2 model (older CFG scale)**.
- No watermark: the reference pipeline applies none.

## Reference editing

The base models do not read references: a Krea 2 edit LoRA (the community identity-edit and general-edit LoRAs trained
with the krea2edit-trainer ai-toolkit extension) teaches them to. Graft follows that recipe (the trainer's geometry
contract, Apache-2.0):

- **Text encode (Krea 2 edit)**: the instruction is encoded with the pictures in the user turn (one vision block per
  picture, then the instruction), at its own length, the same 12 hidden states, the 34-token system prefix dropped; the
  picture features stay in the conditioning. `grounding_px` (default 768) caps the longest side the encoder sees: lower
  follows the instruction more, higher keeps more likeness. The text encoder needs its vision tower (Load text encoder,
  vision auto; the Qwen3-VL-4B release files include it).
- **Krea 2 edit reference**: the picture is fitted to the output size (`target`: the Empty latent the Sampler starts from),
  encoded with the VAE and attached to the conditioning. `fit` (trained): the aspect is kept inside the output, a near
  match (within 8 %) is centre-cropped to fill it, otherwise the picture is centre-cropped so its fitted size lands on the
  16-pixel grid exactly; `crop`: centre-cropped to the output's aspect. In the transformer the reference is clean tokens at
  the same flow time, RoPE frame 1 (2 for a second one), on the output's rows and columns (`aligned`; a smaller reference
  sits at the fractional centre). `beside` puts it right of the canvas (the layout pin is gone: a person into a scene is
  scene aligned, person beside), `bag of features` (experimental) gives all its tokens the centre. `boost` adds log(boost)
  to the attention from the output's tokens to the reference (above 1 pulls toward its look; 1 is off). Only the output's
  tokens are read back.
- Two-picture edits: the scene as `image` and the first reference, the subject as `image_2` and the second (at most two).
- Turbo: 8 steps, CFG 1. Removals and other large deletions want Raw at about 20 steps with CFG 3 and a negative from a second Text encode (Krea 2 edit) with an
  empty instruction and the same pictures; the negative takes the positive's references, so it needs no reference node.
- Generate at 2 megapixels or less. The plain Reference latent node also works (aligned, boost 1; a latent larger than
  the output is cropped and resized in latent space, which softens it).
- Template **Krea 2 Turbo edit a picture**; example `examples/krea-2-edit.graft` (edits `input/source.png`).

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: in an edit workflow up to two pictures go into **Text encode (Krea 2 edit)** and, sized and encoded, into **Krea 2 edit reference**, as `image 1` and `image 2`. A negative encoder of the same node gets them too. The plain Krea 2 encoder reads words only and names the edit encoder.

## Limits

- Reference editing needs a Krea 2 edit LoRA: the base models were not trained with references.
- diffusers-named LoRA tensors (`transformer.transformer_blocks.N.attn.to_q`) do not map.
- No fitted latent preview map: the live preview uses the worker's 16-channel fallback.
- No inpainting.

## Measured for 0.1.0

Turbo as scaled fp8, Raw as int8, the text encoder in int8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [Krea 2 Raw text to image, 28 steps](../../assets/templates/krea-2-raw-28-steps.graft) | 1024x1024 | 66 s (62 s)\* | 14.9 GB | – | – |
| [Krea 2 Raw text to image, 52 steps](../../assets/templates/krea-2-raw-text-to-image.graft) | 1024x1024 | 118 s (114 s)\* | 14.9 GB | – | – |
| [Krea 2 Turbo edit a picture](../../assets/templates/krea-2-edit.graft) | 1024x1024 | 22 s (18 s)\* | 15.4 GB | – | – |
| [Krea 2 Turbo hires fix](../../assets/templates/krea-2-hires-fix.graft) | 1536x1536 | 32 s (27 s)\* | 16.2 GB | – | – |
| [Krea 2 Turbo image to image](../../assets/templates/krea-2-img2img.graft) | 1008x1008 | 12 s (8.5 s)\* | 14.4 GB | – | – |
| [Krea 2 Turbo text to image](../../assets/templates/krea-2-text-to-image.graft) | 1024x1024 | 12 s (8.7 s)\* | 14.4 GB | 19 s, 11.2 GB\* | 11 s, 7.6 GB\* |
| [Krea 2 Turbo tiled upscale](../../assets/templates/krea-2-tiled-upscale.graft) | 1536x1536 | 31 s\* | 14.1 GB | – | – |
| [Krea 2 Raw text to image with APG at a high CFG](../../examples/krea-2-raw-apg.graft) | 1024x1024 | 67 s (61 s)\* | 14.9 GB | – | – |
| [Krea 2 Raw text to image with the Turbo LoRA](../../examples/krea-2-raw-turbo-lora.graft) | 1024x1024 | 13 s (9.1 s)\* | 15.1 GB | – | – |
| [Krea 2 Turbo edit a picture, fixed seed](../../examples/krea-2-edit.graft) | 1024x1024 | 22 s (18 s)\* | 15.3 GB | – | – |
| [Krea 2 Turbo text to image, fixed seed](../../examples/krea-2-turbo.graft) | 1024x1024 | 13 s (8.8 s)\* | 14.4 GB | – | – |

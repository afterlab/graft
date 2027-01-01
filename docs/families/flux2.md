# FLUX.2

FLUX.2 klein 4B and 9B (distilled and base) and FLUX.2 dev from single files, in the `graft.flux2` pack, on the shared sampler, latent,
LoRA and VAE nodes.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | BFL / ComfyUI names, bare or under `model.diffusion_model.`; bf16, fp8 or GGUF (blocks stay quantised). Detected by the shared `double_stream_modulation_img` tensor and the widths: `flux2.klein4b` (3072 wide, 5 double / 20 single blocks), `flux2.klein9b` (4096 wide, 8 / 24) and `flux2.dev` (6144 wide, 8 / 48, guidance embedder, text 15360). Distilled and base files of one size look the same |
| Text encoder | `text_encoders/` | **dev:** Mistral-Small-3 24B (nvfp4 / fp8 mixed / bf16 safetensors or GGUF, about 12 GB at 4 bits), loaded with **Load FLUX.2 text encoder**. **klein:** Qwen3-4B for klein 4B, Qwen3-8B for klein 9B (bf16, fp8 or fp8 mixed); loaded with **Load FLUX.2 klein text encoder** |
| VAE | `vae/` | the FLUX.2 VAE (32 channels, batch-norm statistics) or its small-decoder variant, with **Load VAE** |
| LoRA | `loras/` | ComfyUI / BFL names (`diffusion_model.double_blocks.0.img_attn.qkv`), kohya (`lora_unet_double_blocks_0_img_attn_qkv`) and diffusers / ai-toolkit names; LoRA, LoCon, LoHa, LoKr, DoRA |

## Nodes

- **Load FLUX.2 model** reads the size from the file and outputs `Model<flux2.klein4b>`, `Model<flux2.klein9b>` or `Model<flux2.dev>`.
- **Load FLUX.2 text encoder** (dev): the Mistral-Small-3 encoder; only the 30 blocks the conditioning reads are built (no vision tower, no lm_head). Its nvfp4 file is meant to run resident in its own phase (encode, then the transformer loads); it is not streamed unless `device` says so.
- **FLUX.2 guidance** (dev): the embedded guidance value on a conditioning (default 4; klein ignores it). Leave the sampler CFG at 1.
- **Text encode (FLUX.2)** with a dev encoder: the Mistral-Small-3 system turn plus the prompt as the user turn (no generation prompt), padded to 512 tokens (pads kept), hidden states after layers 10, 20 and 30 side by side (15360 wide). With a klein encoder: the prompt as one user turn of the Qwen3 chat template with thinking off, padded to 512 tokens (pads kept),
  the hidden states after layers 9, 18 and 27 side by side (7680 wide from Qwen3-4B, 12288 from Qwen3-8B; only 27 of the 36 layers are
  built). A conditioning from the other encoder size is refused at the sampler with the reason.
- **Empty latent (FLUX.2)**: 128 channels at 1/16 of the image size, sides multiples of 16.
- **Reference latent** (shared) adds an encoded picture as a reference; several in a row make a multi-reference edit (references 1, 2, ...
  at FLUX.2's time offsets 10, 20, ...; the prompt calls them image 1, image 2).
- **Sampler**, **VAE encode / decode**, **Upscale latent**, **Load LoRA** (model only) are the shared nodes.

## Defaults and behaviour

- Flow matching on FLUX.2's empirical shift (`mu` from the token count and the step count), no guidance embedding.
- dev: guidance-distilled, 50 steps, guidance 4 embedded in the transformer, CFG 1 (no negative prompt needed), `euler`, `simple`, the same empirical shift. A turbo LoRA (Load LoRA on the model, BFL / ComfyUI / diffusers names resolve through the same index as klein) runs it in about 8 steps.
- Distilled klein: 4 steps, CFG 1, `euler`, `simple`. Base klein: about 50 steps, CFG 4 with an empty or written negative prompt.
- Image to image: Load image, Scale image to one megapixel (divisible by 16), VAE encode, Sampler at denoise 0.6. Hires fix: Upscale latent
  1.5 and a second Sampler at denoise 0.45. Editing: one Reference latent per picture (each scaled to about one megapixel) on the
  positive conditioning.
- Templates: FLUX.2 klein text to image, image to image, hires fix, edit that keeps the person; FLUX.2 dev text to image. Examples: `examples/flux2-klein-4b.graft`,
  `flux2-klein-edit.graft`, `flux2-klein-9b-gguf.graft`, `flux2-dev.graft`.
- The network is diffusers' `Flux2Transformer2DModel` with its block loops on the shared patch points (`flux2.pre_blocks`,
  `flux2.double.block.<i>.post`, `flux2.single.block.<i>.post`) and its attention on the shared call site.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: each picture of the asset is sized (1 megapixel, multiples of 16), encoded with the workflow's VAE and added as a reference behind those already wired, and the prompt gets `image 1`, `image 2` for it. The workflow has to load one VAE of this family.

## Limits

No inpainting graphs. Text encoder LoRA keys are not applied (leave the LoRA node's clip input empty). A FLUX.2 kohya LoRA may be listed
as FLUX.1 in the model list (the shared LoRA detection looks at block names only); it loads on a FLUX.2 model all the same. The klein 9B and FLUX.2 dev
weights are under a non-commercial licence; klein 4B is Apache-2.0. dev at 24 GB: the Q3 GGUF is about 16 GB and the 4-bit text encoder about 12 GB, so they run one after the other. Qwen3 and Mistral text-encoder LoRA keys are not applied. dev has no image-edit templates here (multi-reference conditioning works as for klein through Reference latent).

## Measured for 0.1.0

dev as Q3_K_M GGUF with its text encoder in 4 bits, klein 4B in bf16, klein 9B as Q4_K_M GGUF. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [FLUX.2 dev text to image](../../assets/templates/flux2-dev-text-to-image.graft) | 1024x1024 | 177 s (164 s)\* | 16.8 GB | 200 s, 9.8 GB\* | – |
| [FLUX.2 klein edit that keeps the person](../../assets/templates/flux2-klein-identity-edit.graft) | 1024x1024 | 10 s (3.7 s)\* | 10.6 GB | – | – |
| [FLUX.2 klein hires fix](../../assets/templates/flux2-klein-hires-fix.graft) | 1536x1536 | 14 s (3.3 s) | 19.9 GB | – | – |
| [FLUX.2 klein image to image](../../assets/templates/flux2-klein-img2img.graft) | 992x992 | 4.2 s (1.1 s)\* | – | – | – |
| [FLUX.2 klein text to image](../../assets/templates/flux2-klein-text-to-image.graft) | 1024x1024 | 3.2 s (1.2 s)\* | – | 6.3 s, 8.6 GB\* | 7.5 s, 6.0 GB\* |
| [FLUX.2 dev depth ControlNet](../../examples/flux2-dev-fun-controlnet.graft) | 1024x1024 | 102 s (83 s)\* | 16.4 GB | – | – |
| [FLUX.2 dev text to image, 20 steps](../../examples/flux2-dev.graft) | 1024x1024 | 79 s (72 s)\* | 17.2 GB | – | – |
| [FLUX.2 klein 4B edit with two pictures](../../examples/flux2-klein-edit.graft) | 1024x1024 | 8.5 s (3.7 s)\* | 16.4 GB | – | – |
| [FLUX.2 klein 4B text to image](../../examples/flux2-klein-4b.graft) | 1024x1024 | 3.2 s (1.1 s)\* | – | – | – |
| [FLUX.2 klein 9B text to image](../../examples/flux2-klein-9b-gguf.graft) | 1024x1024 | 11 s (3.5 s) | 15.8 GB | – | – |

# FLUX 3 Image Klein

FLUX 3 Image Klein (distilled and base) and its prompt upsampler from single files, in the `graft.flux2` pack, on the shared sampler,
LoRA, reference and VAE nodes.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | BFL names, bare or under `model.diffusion_model.`; bf16 safetensors or GGUF (blocks stay quantised). Detected by the per-mode modulation `early_stream_modulations.image.lin` with the klein widths (3072 wide, text 20480): `flux3.klein` is the step-distilled file (a flow map: it also has `ref_time_in`), `flux3.base` the undistilled one. 5 mode blocks per token mode, 28 joint single blocks, 24 heads of 128 |
| Text encoder | `text_encoders/` | Qwen3-VL-4B (bf16, fp8, int8 safetensors or GGUF), loaded with **Load FLUX 3 text encoder** |
| VAE | `vae/` | the FLUX.2 VAE (32 channels, batch-norm statistics) with **Load VAE**, then **FLUX.2 VAE for FLUX 3** (the same weights typed for FLUX 3 latents) |
| Prompt upsampler | anywhere | the Qwen3.5-9B fine-tune as a llama.cpp GGUF (detected as `text_encoder` / `qwen35_9b`) and its GGUF mmproj vision file (`qwen35_9b_mmproj`), with **Load FLUX 3 prompt upsampler**. Its four system prompts ship with the weights as `system_prompts.json` (keys `t2i`, `i2i`, `t2i_bbox`, `i2i_bbox`); put that file beside the upsampler or the mmproj file (`<model name>.system_prompts.json` also works, or `system_prompt_<mode>.txt`). Graft does not ship these texts |
| LoRA | `loras/` | BFL names (`diffusion_model.single_blocks.0.q_proj`), kohya (`lora_unet_single_blocks_0_q_proj`) and diffusers names; LoRA, LoCon, LoHa, LoKr, DoRA |

## Nodes

- **Load FLUX 3 model** outputs `Model<flux3.klein>` or `Model<flux3.base>` and puts the `flux3.schedule` sampler hook on the model.
- **Load FLUX 3 text encoder** builds the 32 layers the conditioning reads (no vision tower, no lm_head).
- **Text encode (FLUX 3)**: the prompt as one user turn of the Qwen3-VL chat template, as written (no weight markup: line breaks and
  brackets reach the encoder), right-padded to a multiple of 80 tokens with the pads at position 1 and kept, truncated at 8192; the
  hidden states after layers 4, 8, ..., 32 side by side (20480 wide). An optional **layout** is appended as the caption's box table.
- **FLUX.2 VAE for FLUX 3**, **Empty latent (FLUX 3)** (128 channels at 1/16, sides multiples of 16).
- **FLUX 3 reference image** sizes a picture as the release does: `one` (the only reference of an edit) downscales it so its canvas fits
  under 4 megapixels and reflect-pads it to the 16-pixel grid, with the canvas size (generate at it) and the box to crop the decoded
  picture back to; `several` fits each reference under 1 megapixel and centre-crops it to the grid. Then VAE encode and **Reference
  latent** (shared), one per reference, in order (the prompt and the upsampler call them the first image, the second image, ...).
- **FLUX 3 layout box** places one element: a box (x0, y0, x1, y1 in 0..1), an id and a description; source `target` adds new content,
  `reference N` takes or moves an element of reference N (its box there is `source_box`). Chain several.
- **Load FLUX 3 prompt upsampler** and **FLUX 3 prompt upsampler**: one greedy generation that expands a short request into the caption
  FLUX 3 is trained on. With pictures it writes the edit instruction from them (needs the mmproj file); with a layout it writes the layout
  caption, cites every box as `<id>`, appends the box table and keeps the given boxes exactly.
- **Sampler**, **VAE encode / decode**, **Upscale latent**, **Load LoRA** (model only), **Reference latent** are the shared nodes.

## Defaults and behaviour

- Rectified flow on the constant sigma shift 6.93 over `linspace(1, 1/n, n)`; the `simple` scheduler's full schedules are made exactly
  the release's by the `flux3.schedule` hook (other schedulers, partial and wired schedules are left alone).
- Distilled (`flux3.klein`): 16 Euler steps, CFG 1; each network call also gets the sigma the step jumps to (the flow map's target time,
  from the hook). Use Euler: a multi-stage sampler gets the next schedule value as the target.
- Base (`flux3.base`): 50 Euler steps, CFG 3.5 (standard CFG) with an empty or written negative prompt.
- Image tokens sit at RoPE positions (0, row / 2, col / 2, 0); references at l = -1, -2, ... run through their own mode blocks at time 0
  and produce no output; text tokens at (0, 0, 0, i).
- Templates: FLUX 3 Image Klein text to image, image to image, hires fix. Examples: `examples/flux3-klein.graft`,
  `flux3-klein-base.graft`, `flux3-klein-edit.graft` (two references and a layout box), `flux3-upsampler.graft` (a request and an edit
  instruction through the upsampler, then rendered).
- The network is diffusers' `Flux3Transformer2DModel` with its block loops on the shared patch points (`flux3.pre_blocks`,
  `flux3.txt.block.<i>.post`, `flux3.image.block.<i>.post`, `flux3.cond.block.<i>.post`, `flux3.single.block.<i>.post`) and its
  attention on the shared call site (QK norm and RoPE in float32).

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: each picture goes through **FLUX 3 reference image** (`several` when there is more than one), the FLUX 3 VAE and Reference latent, and the prompt calls it `the first image`, `the second image`.

## Limits

No inpainting. The box layout is read from the text (as the release does); the boxes of the shared Reference latent node are not used by
FLUX 3. Text-encoder LoRA keys are not applied. Prompts are encoded one per call (positive and negative windows may differ in length, so
they run as separate network calls). A prompt of more than 8160 tokens is padded to the next multiple of 80 (8240) instead of the
release's 8192 cap. Up to 10 reference pictures for the upsampler. The upsampler's edit mode needs the mmproj file; without it, only
text to image upsampling works.

## Measured for 0.1.0

Q4_K_M GGUF files, the text encoder in int8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [FLUX 3 Image Klein hires fix](../../assets/templates/flux3-klein-hires-fix.graft) | 1536x1536 | 34 s (25 s) | 13.3 GB | – | – |
| [FLUX 3 Image Klein image to image](../../assets/templates/flux3-klein-img2img.graft) | 992x992 | 11 s (7.5 s)\* | 7.8 GB | – | – |
| [FLUX 3 Image Klein text to image](../../assets/templates/flux3-klein-text-to-image.graft) | 1024x1024 | 14 s (8.1 s)\* | 6.8 GB | 14 s, 4.7 GB\* | 15 s, 6.8 GB\* |
| [FLUX 3 Image Klein Base text to image](../../examples/flux3-klein-base.graft) | 1024x1024 | 53 s (51 s)\* | 6.8 GB | – | – |
| [FLUX 3 Image Klein edit with two pictures and a layout box](../../examples/flux3-klein-edit.graft) | 1024x1024 | 15 s (13 s)\* | 5.5 GB | – | – |
| [FLUX 3 Image Klein text to image, fixed seed](../../examples/flux3-klein.graft) | 1024x1024 | 9.6 s (8.1 s)\* | 4.7 GB | – | – |
| [FLUX 3 Image Klein with prompts rewritten by the upsampler](../../examples/flux3-upsampler.graft) | 1024x1024 | 231 s (24 s)\* | 17.2 GB | – | – |

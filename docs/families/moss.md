# MOSS-Image

A 5B single-stream DiT from OpenMOSS (Base and SFT releases) and its fine-tunes (Kromoss, lodestones), Apache-2.0. Text conditioning is
the final hidden states of Qwen3.5-9B; the latent is the FLUX.2 VAE's 128-channel, 2x2-packed latent (1/16 of the image size). Prompts
can be natural language, tag lists or JSON layouts.

## Files

| Role | Where | Notes |
|---|---|---|
| Diffusion model | `diffusion_models/` | Base, SFT and Kromoss, bf16 or int8 / ConvRot (Comfy-Org single files, fused `layers.N.proj.qkv`), optionally under `model.diffusion_model.`; a merged copy of the vendor's own names (split `proj.q/k/v`, plain float) is fused on load; detected as `diffusion_model` / `moss` |
| Text encoder | `text_encoders/` | Qwen3.5-9B (bf16, int8 / ConvRot or w4a8, subtype `qwen35_9b`), loaded with **Load text encoder**, family `moss` |
| VAE | `vae/` | the FLUX.2 VAE: `flux2-vae_small` (full encoder, small decoder: the release's choice) or `flux2-vae`, loaded with **Load VAE**, family `moss` |
| LoRA | `loras/` | split q/k/v names (`diffusion_model.layers.N.proj.q.lora_down.weight` + alpha: the Kromoss DMD LoRAs; `layers.N.proj.q.lora_A` without `.weight`: the MOSS edit LoRA), fused names (`layers.N.proj.qkv`, PEFT or kohya `lora_unet_layers_N_proj_qkv`); split names land in their rows of the fused projection |

## Nodes

- **Load MOSS-Image model**: the DiT (weight_dtype auto / bf16 / fp8_e4m3fn; int8 / ConvRot files stay quantised; compute bf16 on a GPU,
  float32 on a CPU-only worker). `uncond_skip_layer` (advanced, default 22, -1 = off) is the block the negative side of CFG skips.
- **Load text encoder** (family `moss`): Qwen3.5-9B, every layer.
- **Text encode (MOSS-Image)**: the Qwen3.5 chat template with thinking on, the final hidden states, up to 4096 tokens, one prompt at a
  time without padding (the encoder's linear-attention layers would see padding). The prompt is passed through unchanged.
- The shared **Empty latent** (arch `moss`: 128 channels, sides a multiple of 16), **Sampler**, **VAE encode / decode**, **Load LoRA**,
  **Reference latent** (edit), **Set flow shift**.

## Defaults

Flow matching at model time sigma (the network sees 1000 sigma) with sigma shift 5, Euler, 50 steps, CFG 3 on the simple schedule, the
negative side skipping block 22 (the release's `uncond_skip_layers=(22,)`: two passes per step). About 1 to 2 megapixels (0.25 to 4 MP
work), sides multiples of 16. Recommended negative: `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`. Kromoss with an 8-step
DMD LoRA: 8 Euler steps at CFG 1 (no negative pass), shift 5. The edit LoRA: 30 Euler steps at CFG 4.

Layout prompts (experimental in the release): a JSON object with `summary` (`meta`, `canvas`, `caption`) and `items` (`label`
text or object, `caption`, `text`, `bbox` as `[y_min, x_min, y_max, x_max]` in pixels from the image centre), with
`"bbox_coord_space": "abs_centralized"` and `"bbox_format": "yxyx"`; keep the boxes consistent with the output size.

Templates: MOSS-Image text to image, image to image, hires fix, edit a picture, text to image with a layout, and Kromoss text to
image, 8 steps (a DMD LoRA). Examples: `moss` (SFT,
1024x1024, 28 Euler steps, CFG 3), `moss-edit` (the edit LoRA on one reference, 30 steps, CFG 4).

## Behaviour

- Each item of a batch (each CFG side) runs at its own text length, as the reference does, so no padding reaches any attention. The
  42 blocks go through `patches.run_blocks` (hook points `moss.pre_blocks`, `moss.block.<i>.post`) and every attention through
  `components/attention.py`.
- Skip-layer guidance and the unconditional skip pass `skip_layers` to the network, which skips whole blocks.
- Edit (the MOSS edit LoRA, adapter_config `moss-edit-lora`): references added with **Reference latent** (VAE Encode with the FLUX.2 VAE)
  become extra tokens at t = 0, reference k at RoPE (k + 1, 0, centred row, centred column); reference queries attend only to the
  references, text and target queries to every token. Their per-block K/V are computed once per sampling run and skip set and reused
  at every step and for both CFG sides (about 50 MB per block for a one-megapixel reference, in the compute dtype). Add the reference
  to both the prompt and the negative.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: each picture is sized (1 megapixel), encoded and added on the prompt and on the negative prompt, called `image 1`, `image 2`.

## Limits

- The reference's scheduler snaps sigmas to its 1000-step training grid and ends at sigma 0.024; the shared simple schedule does
  neither, so the same seed does not reproduce the reference pixel for pixel.
- The reference RoPE frame axis of the edit LoRA's references is read from its published description (unconfirmed).
- The MOSS colour / depth control LoRA (a replaced 384-channel `video_embedder` and control latents) and the ai-toolkit edit layout are
  not supported (its `video_embedder` tensors are reported as stray keys).

## Measured for 0.1.0

A community fine-tune of MOSS-Image in int8, the text encoder in w4a8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [MOSS-Image edit a picture](../../assets/templates/moss-edit.graft) | 992x992 | 47 s (41 s)\* | 10.8 GB | – | – |
| [MOSS-Image hires fix](../../assets/templates/moss-hires-fix.graft) | 1536x1536 | 209 s (166 s)\* | 18.4 GB | – | – |
| [MOSS-Image image to image](../../assets/templates/moss-img2img.graft) | 992x992 | 74 s (57 s)\* | 8.3 GB | – | – |
| [MOSS-Image text to image](../../assets/templates/moss-text-to-image.graft) | 1024x1024 | 66 s (63 s)\* | 8.4 GB | 67 s, 6.9 GB\* | 66 s, 7.4 GB\* |
| [MOSS-Image text to image with a layout](../../assets/templates/moss-layout.graft) | 1024x1024 | 117 s (65 s)\* | 14.9 GB | – | – |
| [MOSS-Image edit a picture, fixed seed](../../examples/moss-edit.graft) | 992x992 | 86 s (42 s)\* | 17.4 GB | – | – |
| [MOSS-Image text to image, 28 steps](../../examples/moss.graft) | 1024x1024 | 39 s (36 s)\* | 6.9 GB | – | – |

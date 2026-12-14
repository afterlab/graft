# FLUX.2

FLUX.2 klein 4B and 9B (distilled and base) from single files, in the `graft.flux2` pack, on the shared sampler, latent, LoRA and
VAE nodes. FLUX.2 dev (the Mistral text encoder) is a separate package.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | BFL / ComfyUI names, bare or under `model.diffusion_model.`; bf16, fp8 or GGUF (blocks stay quantised). Detected by the shared `double_stream_modulation_img` tensor and the widths: `flux2.klein4b` (3072 wide, 5 double / 20 single blocks) and `flux2.klein9b` (4096 wide, 8 / 24). Distilled and base files of one size look the same |
| Text encoder | `text_encoders/` | Qwen3-4B for klein 4B, Qwen3-8B for klein 9B (bf16, fp8 or fp8 mixed); loaded with **Load text encoder**, family `flux2` |
| VAE | `vae/` | the FLUX.2 VAE (32 channels, batch-norm statistics) or its small-decoder variant, with **Load VAE** |
| LoRA | `loras/` | ComfyUI / BFL names (`diffusion_model.double_blocks.0.img_attn.qkv`), kohya (`lora_unet_double_blocks_0_img_attn_qkv`) and diffusers / ai-toolkit names; LoRA, LoCon, LoHa, LoKr, DoRA |

## Nodes

- **Load FLUX.2 model** reads the size from the file and outputs `Model<flux2.klein4b>` or `Model<flux2.klein9b>`.
- **Text encode (FLUX.2)**: the prompt as one user turn of the Qwen3 chat template with thinking off, padded to 512 tokens (pads kept),
  the hidden states after layers 9, 18 and 27 side by side (7680 wide from Qwen3-4B, 12288 from Qwen3-8B; only 27 of the 36 layers are
  built). A conditioning from the other encoder size is refused at the sampler with the reason.
- **Empty latent (FLUX.2)**: 128 channels at 1/16 of the image size, sides multiples of 16.
- **Reference latent** (shared) adds an encoded picture as a reference; several in a row make a multi-reference edit (references 1, 2, ...
  at FLUX.2's time offsets 10, 20, ...; the prompt calls them image 1, image 2).
- **Sampler**, **VAE encode / decode**, **Upscale latent**, **Load LoRA** (model only) are the shared nodes.

## Defaults and behaviour

- Flow matching on FLUX.2's empirical shift (`mu` from the token count and the step count), no guidance embedding.
- Distilled klein: 4 steps, CFG 1, `euler`, `simple`. Base klein: about 50 steps, CFG 4 with an empty or written negative prompt.
- Image to image: Load image, Scale image to one megapixel (divisible by 16), VAE encode, Sampler at denoise 0.6. Hires fix: Upscale latent
  1.5 and a second Sampler at denoise 0.45. Editing: one Reference latent per picture (each scaled to about one megapixel) on the
  positive conditioning.
- Templates: FLUX.2 klein text to image, image to image, hires fix, identity by editing. Examples: `examples/flux2-klein-4b.graft`,
  `flux2-klein-edit.graft`, `flux2-klein-9b-gguf.graft`.
- The network is diffusers' `Flux2Transformer2DModel` with its block loops on the shared patch points (`flux2.pre_blocks`,
  `flux2.double.block.<i>.post`, `flux2.single.block.<i>.post`) and its attention on the shared call site.

## Limits

No inpainting graphs. Text encoder LoRA keys are not applied (leave the LoRA node's clip input empty). A FLUX.2 kohya LoRA may be listed
as FLUX.1 in the model list (the shared LoRA detection looks at block names only); it loads on a FLUX.2 model all the same. The klein 9B
weights are under a non-commercial licence; klein 4B is Apache-2.0.

# Qwen-Image 2.1

Qwen-Image 2.1 and its Turbo distillation: a 32-block single-stream transformer (width 4096, 32 heads of 128) over a
64-channel latent at 1/16 of the image size, conditioned by Qwen3-VL-8B, decoded by the RGBA Qwen-Image 2.1 VAE. Ported
from diffusers (Apache-2.0); the official repository ships no model code.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | the single-file release (`img_mlp.gate_up` fused, bare names or a `model.diffusion_model.` prefix): bf16, fp8, int8 / ConvRot int8 (`comfy_quant`) and the other quantised formats stay as stored; GGUF (`Q4_K_M` and others) stays GGUF. diffusers-layout files (`gate_layer` + `proj`) load when their feed-forward weights are plain. Detected as `qwen_image21` by `txt_in.text_norm.weight` |
| Text encoder | `text_encoders/` | a Qwen3-VL-8B file (any of the layouts and storages Load text encoder reads, e.g. ConvRot int8); subtype `qwen3vl_8b` |
| VAE | `vae/` | the Qwen-Image 2.1 VAE (64 channels, RGBA, images only) |
| LoRA | `loras/` | the network's own names with `diffusion_model.` / `transformer.` prefixes, dotted or underscored (kohya `lora_unet_transformer_blocks_0_attn_to_q`): `lora_down` / `lora_up` / `alpha` with any rank per module (dynamic-rank files), PEFT `lora_A` / `lora_B`, LyCORIS and `.diff` tensors (the published Turbo LoRA maps all 265 adapters). diffusers-named adapters of the split feed-forward (`img_mlp.gate_layer` / `img_mlp.proj`, as the Pruna step LoRAs name them) land in their halves of the fused layer |

## Nodes

- **Load Qwen-Image 2.1 model** (`LoadQwenImage21Model`): the transformer; `variant` auto (Turbo when the file name says so) / base / turbo
  / 8step / 5step sets the schedule (8step and 5step: the base model with the matching Pruna v0.1 step LoRA); `kv_cache` (on by
  default) keeps the text and condition-image keys and values of the first step: 0.5 MB per token, 2.1 GB for a picture of 1024x1024.
  Where that does not fit the card beside the streamed model, the run goes on without it and the log says so.
- **Load text encoder** with `family: qwen_image21`, **Load VAE** (auto detects the 2.1 VAE).
- **Text encode (Qwen-Image 2.1)**: the release's raw template with the system turn "Comprehend and analyze the provided prompt.",
  the last decoder layer before the final norm, the system turn's tokens dropped, each prompt at its own length; an empty prompt is a
  single space. Plain text: weight markup is removed.
- **Text encode with images (Qwen-Image 2.1)** (`TextEncodeQwenImage21Edit`): an instruction with one to six condition images (edit,
  combine, restyle; every picture of a batch counts as one). Each picture is resized once to about `resolution` x `resolution` pixels
  (1024 by default) at its own aspect ratio, sides multiples of 32 (Lanczos); that picture goes to the Qwen3-VL-8B encoder, composited
  over white when it has alpha (an `alphaN` mask or a fourth channel), and through the VAE with its alpha into latent tokens that take
  the vision slots the encoder reserved. The prompt carries one `<imageN><|vision_start|><|image_pad|><|vision_end|>` block per
  picture, space-joined, before the instruction. Outputs the conditioning and an empty target latent sized like the last picture.
  Encode the negative prompt with the same pictures for CFG above 1 (a text-only negative works but runs its own pass).
- **Empty latent** (`arch: qwen_image21`, sides multiples of 32), **Sampler**, **Upscale latent**, **VAE encode / decode** and their
  alpha versions, **Load LoRA** are the shared nodes.

## Defaults and behaviour

- Flow matching. Pruna step LoRAs (v0.1) on the base model: 8step runs their sigmas 1, 14/15, 6/7, 10/13, 2/3, 6/11, 0.4, 2/9 and
  5step 1, 0.94, 6/7, 2/3, 0.4, unshifted, CFG 1, LoRA strength 1. Base: 40 steps of `simple` with the release's exponential shift (0.5 at 256 tokens to 0.9 at 8192) stretched to a last
  sigma of 0.02, no guidance (CFG 1). Turbo: its 8 saved sigmas (1.0 ... 0.414568), CFG 1; other step counts resample them. CFG above
  1 with a negative prompt is the reference's true CFG.
- Block-causal attention (text causal, the image block bidirectional) through the shared attention call site, as the reference's exact
  multi-pass prefill. Text tokens are modulated from t = 0, so from the second step only the image tokens are computed (KV cache); with
  the cache off every step recomputes the text.
- Prompts of different lengths are never padded into one batch (the reference encodes each alone; padding would move the image's
  positions); prompts of equal length share a call.
- RGBA: **VAE decode with alpha** gives the image and its alpha (1 = opaque); Save image writes it into a PNG or WebP.
- Image to image is Load image, VAE encode, Sampler at denoise below 1; hires fix is Upscale latent and a second Sampler. Templates:
  Qwen-Image 2.1 text to image (RGBA), image to image, hires fix, tiled upscale, edit a picture. Examples: `examples/qwen-image-21-turbo.graft`,
  `examples/qwen-image-21-edit.graft` (two generated RGBA pictures and the example picture as three condition images).
- Edit and multi-reference: the sequence is [text with the condition images in their slots, target], each picture its own
  bidirectional block; the condition images are modulated from t = 0 like the text, so the KV cache holds them too. Entries with
  different picture layouts (a positive with pictures, a negative without) run one at a time.
- Model patches (a Fun ControlNet) hook `qwen_image21.pre_blocks` and `qwen_image21.block.{i}.post`; the patch context carries the
  token layout (`prefix`, `target_tokens`, `cached`, `img_shapes`) and what running extra blocks needs (`temb`, `modulation`,
  `rope`, `rows`, `plan`, `block_call`).
- No watermark: the reference pipeline applies none.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: **Text encode with images** takes up to six pictures, called `the first image` and so on, on the negative prompt as well.

## Limits

- The prompt enhancer is a separate preset of the LLM node.
- The Pruna v0.2 6-step adapters need their sigmas with the resolution-dependent shift on top; the saved-sigmas schedule has no shift,
  so only the v0.1 8- and 5-step adapters have a variant.
- Condition pictures are resized to at least the Qwen3-VL processor's 256 x 256 pixel area; a smaller or very narrow picture is
  refused with a message (its slot count would not match its latent).
- No fitted latent preview map for the 64 channels yet: the live preview uses the worker's neutral fallback (structure, no colour).
- **Editing on small cards:** the key and value cache of three pictures of 1024x1024 takes 6.5 GB. Where it does not fit, as on a card limited
  to 8 GB, every step reads the pictures again: about 3.4 s a step instead of 1. The log says so.
- No inpainting.

## Measured for 0.1.0

Turbo and the text encoder in int8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [Qwen-Image 2.1 edit a picture](../../assets/templates/qwen-image-21-edit.graft) | 1024x1024 | 14 s (5.8 s)\* | 12.0 GB | – | – |
| [Qwen-Image 2.1 hires fix](../../assets/templates/qwen-image-21-hires-fix.graft) | 1536x1536 | 25 s (20 s) | 21.7 GB | – | – |
| [Qwen-Image 2.1 image to image](../../assets/templates/qwen-image-21-img2img.graft) | 992x992 | 8.5 s (5.3 s)\* | 11.9 GB | – | – |
| [Qwen-Image 2.1 text to image](../../assets/templates/qwen-image-21-text-to-image.graft) | 1024x1024 | 7.4 s (5.4 s)\* | 8.6 GB | 12 s, 11.7 GB\* | 12 s, 6.3 GB\* |
| [Qwen-Image 2.1 tiled upscale](../../assets/templates/qwen-image-21-tiled-upscale.graft) | 1536x1536 | 23 s\* | 10.8 GB | – | – |
| [Qwen-Image 2.1 depth ControlNet](../../examples/qwen-image-21-fun-controlnet.graft) | 1024x1024 | 15 s (8.7 s) | 16.5 GB | – | – |
| [Qwen-Image 2.1 edit with three pictures](../../examples/qwen-image-21-edit.graft) | 1024x1024 | 24 s (18 s)\* | 17.5 GB | – | – |
| [Qwen-Image 2.1 prompt enhancer](../../examples/prompt-enhancer-qwen-image-21.graft) | text | 30 s | 8.0 GB | – | – |
| [Qwen-Image 2.1 text to image with a Turbo LoRA](../../examples/qwen-image-21-turbo-lora.graft) | 1024x1024 | 9.8 s (6.1 s)\* | 12.5 GB | – | – |
| [Qwen-Image 2.1 text to image, transparent background](../../examples/qwen-image-21-turbo.graft) | 1024x1024 | 8.5 s (5.6 s)\* | 12.2 GB | – | – |

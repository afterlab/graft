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
| LoRA | `loras/` | the network's own names with `diffusion_model.` / `transformer.` prefixes: kohya-style `lora_down` / `lora_up` / `alpha`, PEFT, LyCORIS and `.diff` tensors (the published Turbo LoRA maps all 265 adapters) |

## Nodes

- **Load Qwen-Image 2.1 model** (`LoadQwenImage21`): the transformer; `variant` auto (Turbo when the file name says so) / base / turbo
  sets the schedule; `kv_cache` (on by default) keeps the text keys and values of the first step.
- **Load text encoder** with `family: qwen_image21`, **Load VAE** (auto detects the 2.1 VAE).
- **Text encode (Qwen-Image 2.1)**: the release's raw template with the system turn "Comprehend and analyze the provided prompt.",
  the last decoder layer before the final norm, the system turn's tokens dropped, each prompt at its own length; an empty prompt is a
  single space. Plain text: weight markup is removed.
- **Empty latent** (`arch: qwen_image21`, sides multiples of 32), **Sampler**, **Upscale latent**, **VAE encode / decode** and their
  alpha versions, **Load LoRA** are the shared nodes.

## Defaults and behaviour

- Flow matching. Base: 40 steps of `simple` with the release's exponential shift (0.5 at 256 tokens to 0.9 at 8192) stretched to a last
  sigma of 0.02, no guidance (CFG 1). Turbo: its 8 saved sigmas (1.0 ... 0.414568), CFG 1; other step counts resample them. CFG above
  1 with a negative prompt is the reference's true CFG.
- Block-causal attention (text causal, the image block bidirectional) through the shared attention call site, as the reference's exact
  multi-pass prefill. Text tokens are modulated from t = 0, so from the second step only the image tokens are computed (KV cache); with
  the cache off every step recomputes the text.
- Prompts of different lengths are never padded into one batch (the reference encodes each alone; padding would move the image's
  positions); prompts of equal length share a call.
- RGBA: **VAE decode with alpha** gives the image and its alpha (1 = opaque); Save image writes it into a PNG or WebP.
- Image to image is Load image, VAE encode, Sampler at denoise below 1; hires fix is Upscale latent and a second Sampler. Templates:
  Qwen-Image 2.1 text to image (RGBA), image to image, hires fix. Example: `examples/qwen-image-21-turbo.graft`.
- No watermark: the reference pipeline applies none.

## Limits

- Text to image only: condition images in the prompt (editing, multi-reference) and the prompt enhancer come with the edit nodes.
- No fitted latent preview map for the 64 channels yet: the live preview uses the worker's neutral fallback (structure, no colour).
- diffusers-named LoRA tensors of the split feed-forward (`img_mlp.gate_layer`, `img_mlp.proj`) do not map onto the fused layer.
- No inpainting.

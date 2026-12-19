# Anima

An anime image model on the Cosmos-Predict2 2B DiT (circlestone-labs). Its text conditioning is Qwen3 0.6B hidden states read by an LLM
adapter that ships inside the diffusion model file and uses T5 token ids as its queries; the VAE is the Qwen-Image VAE (the Wan 2.1 VAE).

## Files

| Role | Where | Notes |
|---|---|---|
| Diffusion model | `diffusion_models/` | base, aesthetic, turbo (bf16 `net.*` release files), Civitai merges (`model.diffusion_model.*`, the DiT only), fp8 copies; detected as `diffusion_model` / `anima` |
| Text encoder | `text_encoders/` | Qwen3 0.6B base (`qwen_3_06b_base`, subtype `qwen3_06b`), loaded with **Load text encoder**, family `anima` |
| VAE | `vae/` | the Qwen-Image VAE (`qwen_image_vae`), loaded with **Load VAE** and handed to Anima through **Qwen-Image VAE for Anima** |
| LoRA | `loras/` | original names (`diffusion_model.blocks.N.self_attn.q_proj`, PEFT or kohya `lora_unet_blocks_N_...`), the LLM adapter (`diffusion_model.llm_adapter.*`), diffusers transformer names (`transformer.transformer_blocks.N.attn1.to_q`) |

A plain Cosmos-Predict2 file (no `llm_adapter.*`, T5-XXL conditioning) is refused with that reason.

## Nodes

- **Load Anima model**: the DiT and its LLM adapter (weight_dtype auto / bf16 / fp8_e4m3fn; compute bf16 on a GPU, float32 on a CPU-only worker).
- **Load text encoder** (family `anima`): Qwen3 0.6B, every layer (the final norm's states are read).
- **Text encode (Anima)**: the prompt as written through Qwen3 (no chat template, at most 512 tokens) plus its T5 ids. `(tag:1.5)`
  weights scale the tag's T5 tokens after the adapter (use larger weights than for SDXL); `\(` `\)` are literal parentheses.
- **Qwen-Image VAE for Anima**: the Qwen-Image VAE typed for Anima latents (the same loaded weights).
- The shared **Empty latent** (arch `anima`: 16 channels, sides a multiple of 16), **Sampler**, **VAE encode / decode**, **Load LoRA**,
  **Set flow shift**.

## Defaults

Flow matching at model time sigma with sigma shift 3 (diffusers' converter: `FlowMatchEulerDiscreteScheduler(shift=3.0)`), er_sde, 30
steps, CFG 4 to 5 on the simple schedule; 512 to 1536 pixels a side. Turbo models: CFG 1, 8 to 12 steps (euler). The model card's
suggested prompt prefix is `masterpiece, best quality, score_7, safe,` and its negative `worst quality, low quality, score_1, score_2,
score_3, artist name, blurry, jpeg artifacts, chromatic aberration` (the aesthetic model does without score tags).

Templates: Anima text to image, Anima image to image, Anima hires fix. Examples: `anima` (base, 1024x1024, 30 er_sde steps, CFG 4.5),
`anima-turbo` (12 Euler steps at CFG 1).

## Behaviour

- Each conditioning entry runs through the LLM adapter once per sampling run; the DiT's 28 blocks go through `patches.run_blocks` (hook
  points `anima.pre_blocks`, `anima.block.<i>.post`) and every attention through `components/attention.py`. With no backend or patch
  the networks match diffusers' `CosmosTransformer3DModel` and `AnimaTextConditioner` exactly (float32, CPU).
- An empty prompt (the usual negative) is one zero token, which the adapter turns into its padding-only context.

## Limits

No latent preview map yet (previews use the neutral fallback). The only control patch is the LLLite depth one
(example `anima-lllite`). Prompt weights act on the
T5 side only; Qwen3 reads the text with the markup removed.

## Measured for 0.1.0

The base model in bf16. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 8 GB |
|---|---|---|---|---|
| [Anima hires fix](../../assets/templates/anima-hires-fix.graft) | 1536x1536 | 38 s (28 s) | 6.1 GB | – |
| [Anima image to image](../../assets/templates/anima-img2img.graft) | 1328x736 | 12 s (8.7 s) | 6.0 GB | – |
| [Anima text to image](../../assets/templates/anima-text-to-image.graft) | 1024x1024 | 12 s (9.2 s) | 5.8 GB | 20 s, 7.0 GB, 57 dB |
| [Anima depth ControlNet](../../examples/anima-lllite.graft) | 1024x1024 | 20 s (9.5 s) | 7.0 GB | – |
| [Anima text to image, fixed seed](../../examples/anima.graft) | 1024x1024 | 13 s (9.2 s) | 7.1 GB | – |

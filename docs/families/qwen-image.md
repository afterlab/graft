# Qwen-Image

Qwen-Image and Qwen-Image 2512 (20B), Qwen-Image-Edit 2509 / 2511 and Qwen-Image-Layered: a 60-block dual-stream MMDiT (width 3072, 24 heads of 128) over the 16-channel
Wan 2.1 / Qwen-Image latent at 1/8 of the image size, packed 2x2 into tokens, conditioned by Qwen2.5-VL-7B. The network is
diffusers' `QwenImageTransformer2DModel` (Apache-2.0) with its attention and block loop on Graft's shared call sites, so
the file's names are the live names.

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | bare names (diffusers, the GGUF releases) or a `model.diffusion_model.` / `diffusion_model.` / `transformer.` prefix: bf16, fp8, mixed fp8 (`comfy_quant`), scaled fp8 and the other quantised formats stay as stored; GGUF (`Q4_K_M` and others, mixed block types) stays GGUF. Detected as `qwen_image` by `txt_norm.weight` and the per-block `txt_mod`; the Edit 2509 / 2511 files have the same tensors (the node's `variant` or the file name tells them apart) |
| Layered transformer | `diffusion_models/` | the same layout plus `time_text_embed.addition_t_embedding.weight` (the layer embedding): detected as `qwen_image.layered` |
| Layered VAE | `vae/` | the RGBA Qwen-Image-Layered VAE (4 image channels; `qwen_image.layered`) |
| Text encoder | `text_encoders/` | a Qwen2.5-VL-7B file (any layout and storage Load text encoder reads, e.g. scaled fp8); subtype `qwen25vl_7b`. The edit models need its vision tower (in the release files; Load text encoder's `vision` auto attaches it on the first picture) |
| VAE | `vae/` | the Wan 2.1 / Qwen-Image VAE |
| LoRA | `loras/` | the network's own module names, bare (the Lightning LoRAs), with a `diffusion_model.` / `transformer.` prefix or PEFT's wrapper, or kohya-style `lora_unet_` underscored; `lora_down` / `lora_up` / `alpha`, PEFT `lora_A` / `lora_B`, LyCORIS and `.diff` tensors. The Lightning 8-step LoRA maps all 720 adapters |

## Nodes

- **Load Qwen-Image model** (`LoadQwenImageModel`): the transformer. `variant`: auto, base, 2512, edit_2509, edit_2511, layered.
  auto reads layered from the weights and edit_2511 from the `__index_timestep_zero__` marker tensor some conversions carry
  (the 2511 GGUF has it), then edit_2511 (a file name with "edit" and "2511"), edit_2509 (with "edit" and no
  2511, the same Edit-Plus pipeline) and 2512 from the file name; base and 2512 sample the same way, edit_2511 builds the
  network with `zero_cond_t` (the reference tokens modulated at t = 0). `budget_gb` (advanced, 0 = no cap) keeps that many GB
  of the model on the card and streams the rest block by block.
- **Seamless tiling** and **Seamless tiling (VAE)**: pictures whose edges join, for a texture that tiles. [Comfy Tatami](tatami.md) turns
  a picture of a surface into the maps of a material with Edit 2509.
- **Load text encoder** with `family: qwen_image`, **Load VAE** (auto detects the Qwen-Image VAE).
- **Text encode (Qwen-Image)**: the release's template and system turn, the last hidden state (after the final norm), the
  template's first 34 tokens dropped, at most 1024 prompt tokens, each prompt at its own length; an empty prompt is a single
  space. Plain text: weight markup is removed.
- **Text encode (Qwen-Image-Edit)** (`TextEncodeQwenImageEdit`): the edit instruction with up to three pictures. Each picture is
  read by the text encoder at the 384x384 area (sides multiples of 32, Lanczos, then the processor's own patch grid) as
  "Picture N: " before the instruction, with the edit system turn and its 64 tokens dropped, no truncation. With `vae`
  connected each picture is also resized to the 1024x1024 area (multiples of 32) and VAE-encoded as a reference latent
  the model attends to after the target's tokens (RoPE frame 1, 2, 3). Encode the negative prompt with this node
  and the same pictures; a plain negative borrows the positive's references.
- **Qwen-Image-Layered input** (`QwenImageLayeredInput`): the picture (and an optional alpha) resized to the 640 or 1024 bucket
  (its aspect, multiples of 32), encoded with the RGBA VAE and attached to both prompts as the condition frame; the latent is
  `[layers + 1, 16, h, w]`: its batch rows are the frames of one picture (row 0 the recomposed picture, rows 1.. the layers),
  which the adapter joins into one sequence per prompt (frame-major tokens). A plain VAE decode shows every row in RGB.
- **Qwen-Image-Layered decode** (`QwenImageLayeredDecode`): rows 1.. decoded with the RGBA VAE: `layers` (`List<Image>`,
  top layer first: the release decodes the background first, so the rows are reversed), `alphas` (`List<Mask>`, 1 = opaque)
  and `count`. Save image maps over both lists (one transparent PNG per layer, numbered in list order: `_00001` is the top
  layer), and Save layers as PSD writes the same order (Layer 1 at the top).
- **Empty latent** (`arch: qwen_image`, sides multiples of 16), **Sampler**, **Upscale latent**, **VAE encode / decode**, **Load
  LoRA** and **Set flow shift** are the shared nodes.

## Defaults and behaviour

- Flow matching: 50 steps of `simple` with the release's exponential shift (0.5 at 256 tokens to 0.9 at 8192) stretched to a last
  sigma of 0.02, true CFG 4 (the guided prediction rescaled per packed token to the conditional one's norm). Wire a negative
  prompt; CFG 1 runs one pass per step.
- Prompts of different lengths share a call padded and masked; the text positions start after the image's, so padding moves
  nothing.
- Lightning LoRAs (8 or 4 steps): strength 1, CFG 1, the step count of the LoRA and **Set flow shift** fixed at mu = ln 3 (1.0986),
  as their published scheduler config. Example: `examples/qwen-image-lightning.graft`.
- A Q4 GGUF (13.3 GB) with CFG does not fit a 24 GB card whole: `budget_gb` 12 keeps most of it resident (example:
  `examples/qwen-image.graft`).
- Image to image is Load image, VAE encode, Sampler at denoise below 1; hires fix is Upscale latent and a second Sampler. Templates:
  Qwen-Image text to image, image to image, hires fix.
- Edit 2509 / 2511: 40 steps, true CFG 4 with `" "` as the negative (an empty one), the same shift as text to image (mu from the
  output's tokens only). The output size is the Sampler's latent: the templates VAE-encode the first picture scaled to about
  1 MP (multiples of 32) for it, the release's default size. Templates: Qwen-Image-Edit edit a picture, Qwen-Image-Edit edit that keeps the person
  (Picture 1 the person, Picture 2 an outfit, place or style). Examples: `examples/qwen-image-edit.graft`,
  `examples/qwen-image-edit-two-images.graft`.
- Layered: 50 steps, true CFG 4 with the norm rescale (the model card's `cfg_normalize`), 4 layers at the 640 bucket (the model
  card's recommendation; 1024 is the other bucket). The shift is the release's linear one, mu = sqrt(condition tokens / 256)
  (2.5 at 640x640), no terminal, applied by the model's `qwen_image.layered_shift` sampler hook to the unshifted schedule (a Set
  flow shift node replaces it). The layer embedding's index 0 and the layer 3-D RoPE (layer frames 0.., the condition frame
  at -1) are the network's. Template: Qwen-Image-Layered split a picture into layers; example: `examples/qwen-image-layered.graft`.
- Patch points for model patches (control): `qwen_image.pre_blocks`, `qwen_image.blocks` (one point after each block) and
  `qwen_image.post_blocks`.
- No watermark: the reference pipelines (text to image, Edit-Plus, Layered) apply none.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: **Text encode (Qwen-Image-Edit)** takes up to three pictures as `Picture 1` ... `Picture 3`, on the negative prompt as well. The plain Qwen-Image encoder reads words only and names the edit one.

## Limits

- Layered needs a caption in the positive prompt (the release captions the picture itself when the prompt is empty): the
  Qwen-Image-Layered template captions it with Describe image and the `qwen_image_layered_caption` preset (Load LLM with a
  Qwen2.5-VL or Qwen3-VL file); disconnect it and write the caption instead.
- Edit and text-to-image files cannot be told apart by their tensors: name the file (edit, 2509 / 2511) or set `variant`.
  The original Qwen-Image-Edit (before 2509) is not a target: it loads as edit_2509 and runs the Edit-Plus prompt, not its own.
- Reference pictures of one call share their sizes across both prompts (the same pictures on positive and negative).
- Layered splits one picture per run (the latent's batch is its frames); its shift is computed from the latent's frame size.
- Model patches (control) see the reference tokens after the target's; the ControlNet residual path is text to image only.
- LoRA files get no arch from the built-in LoRA rule, so a LoRA picker is not filled automatically: pick the file.
- No inpainting.

## Measured for 0.1.0

Q4_K_M GGUF files, the text encoder in fp8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [Qwen-Image hires fix](../../assets/templates/qwen-image-hires-fix.graft) | 1536x1536 | 183 s (169 s) | 14.8 GB | – |
| [Qwen-Image image to image](../../assets/templates/qwen-image-img2img.graft) | 1328x1328 | 153 s (141 s)\* | 14.7 GB | – |
| [Qwen-Image text to image](../../assets/templates/qwen-image-text-to-image.graft) | 1328x1328 | 146 s (140 s)\* | 14.4 GB | 153 s, 11.4 GB\* |
| [Qwen-Image-Edit edit a picture](../../assets/templates/qwen-image-edit.graft) | 1024x1024 | 153 s (141 s) | 15.0 GB | – |
| [Qwen-Image-Edit edit that keeps the person](../../assets/templates/qwen-image-edit-identity.graft) | 1376x768 | 226 s (217 s)\* | 16.3 GB | – |
| [Qwen-Image-Layered split a picture into layers](../../assets/templates/qwen-image-layered.graft) | 640x640 | 228 s (199 s)\* | 15.0 GB | – |
| [Qwen-Image canny ControlNet](../../examples/qwen-image-fun-controlnet.graft) | 1024x1024 | 68 s (60 s)\* | 15.9 GB | – |
| [Qwen-Image text to image with the Lightning LoRA, 8 steps](../../examples/qwen-image-lightning.graft) | 1024x1024 | 20 s (11 s)\* | 12.7 GB | – |
| [Qwen-Image text to image, 30 steps](../../examples/qwen-image.graft) | 1024x1024 | 63 s (58 s)\* | 13.0 GB | – |
| [Qwen-Image-Edit edit a picture, 20 steps](../../examples/qwen-image-edit.graft) | 1024x1024 | 79 s (71 s)\* | 13.8 GB | – |
| [Qwen-Image-Edit edit with two pictures](../../examples/qwen-image-edit-two-images.graft) | 1024x1024 | 126 s (109 s) | 15.1 GB | – |
| [Qwen-Image-Layered split a picture into layers, 30 steps](../../examples/qwen-image-layered.graft) | 640x640 | 127 s (121 s)\* | 13.6 GB | – |

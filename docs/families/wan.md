# Wan 2.1 and Wan 2.2

The Wan video DiTs of Wan-Video/Wan2.1 and Wan2.2 (Apache-2.0): text to video, image to video and first/last frame to
video. One network serves every variant (the sizes come from the file): Wan 2.1 T2V 1.3B (width 1536, 30 blocks, 12
heads) and 14B (5120, 40, 40), Wan 2.1 I2V 14B and FLF2V 14B (36 input channels: the noisy latent, a 4-channel frame mask
and the encoded conditioning frames, plus a CLIP ViT-H image projection), the two experts of Wan 2.2 T2V A14B and I2V
A14B (high noise and low noise, the 14B layout) and Wan 2.2 TI2V 5B (3072, 30, 24) on the 48-channel Wan 2.2 latent.
Ported from the official code with its parameter names, which the released files, GGUF releases and LoRAs use; checked
against diffusers' WanTransformer3DModel on tiny weights.

Two families by latent space: `wan21` (the 16-channel Wan 2.1 VAE, 8x spatial: Wan 2.1 and Wan 2.2 A14B) and `wan22`
(the 48-channel Wan 2.2 VAE, 16x spatial: TI2V 5B). Clips are 4n+1 frames (4 pixel frames per latent frame after the
first).

## Files

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | single-file releases, bare or with a `model.diffusion_model.` prefix: bf16 / fp16, scaled fp8, the other quantised formats and GGUF stay as stored |
| Text encoder | `text_encoders/` | umT5-XXL (bf16, fp16, scaled fp8 or GGUF; the file's embedded tokenizer or the bundled one) |
| VAE | `vae/` | the Wan 2.1 VAE (shared with Qwen-Image) for `wan21`, the Wan 2.2 VAE for `wan22` |
| CLIP vision | `clip_vision/` | CLIP ViT-H/14, for Wan 2.1 I2V and FLF2V only |
| LoRA | `loras/` | the release names with `diffusion_model.` (ComfyUI, musubi-tuner, the lightx2v step-distillation LoRAs with `diff` / `diff_b` tensors), kohya's `lora_unet_` names, diffusers' names (`blocks.N.attn1.to_q`) and PEFT `lora_A` / `lora_B`; see LoRA below |

## Nodes

- **Load Wan model** (`LoadWanModel`): the transformer. The variant and its schedule come from the shapes; `expert` tells a
  Wan 2.1 14B file from a Wan 2.2 A14B expert when the file name does not (`high_noise` / `low_noise`). A 14B model
  that does not fit the card streams block by block (the worker's memory mode decides); `budget_gb` (VRAM budget)
  keeps that many GB of it on the card and streams the rest, so a 16 GB fp8 file runs next to its text encoder and VAE.
- **Load Wan text encoder** (`LoadWanTextEncoder`, `family` wan21 or wan22) and **Text encode (Wan)**: the release
  recipe (HTML entities decoded, whitespace collapsed, at most 512 tokens, the padding zeroed).
- **Wan image to video** (`WanImageToVideo`): with the Wan 2.1 VAE, the start picture (and the end picture for first/last
  frame) is encoded with gray frames between into the conditioning channels with its frame mask, on both prompts; the CLIP
  vision file adds the CLIP features Wan 2.1 I2V and FLF2V need. `guides` takes keyframes from **Frame guide** nodes
  (role keyframe, any frame; frame 0 is the start picture and -1 the end picture, which FLF2V's CLIP features use):
  each picture is kept at its frame in the conditioning frames and the mask. With the Wan 2.2 VAE (TI2V 5B), the start picture
  becomes latent frame 0, kept clean (model time 0 on its tokens) while the rest is generated. Without pictures it gives
  an empty latent (text to video).
- **Load VAE** (`family` wan21 / wan22), **Empty latent** (`arch` wan21 / wan22, `frames`), **Sampler**, **VAE decode
  video**, **Load LoRA** are the shared nodes.

## Defaults and behaviour

- Flow matching with the release's sigma shift per variant: T2V 1.3B shift 8, CFG 6; T2V 14B and I2V 14B shift 5, CFG 5;
  FLF2V 14B shift 16; Wan 2.2 T2V A14B shift 12; Wan 2.2 I2V A14B shift 5; TI2V 5B shift 5, CFG 5. 16 fps (TI2V 5B: 24).
  UniPC is the release's solver: on flow models `uni_pc` runs it as the release does (order 2, bh2, on the plain schedule).
- Wan 2.2 A14B: wire the high-noise expert to the Sampler's `model` and the low-noise one to `model_2`; the hand-off is at
  model time 0.875 (T2V) or 0.9 (I2V). The release guidance is per expert: T2V 4 (high) and 3 (low, `cfg_2`), I2V 3.5
  and 3.5. A LoRA for an expert (such as a 4-step distillation LoRA pair) goes on that expert's Load LoRA.
- The release's negative prompt is the templates' default.
- Templates: Wan 2.1 text to video, Wan 2.1 image to video, Wan 2.1 first and last frame to video, Wan 2.2
  A14B text to video, Wan 2.2 A14B image to video, 4 steps, Wan 2.2 TI2V 5B image to video. Examples:
  `examples/wan21-t2v-1.3b.graft`, `examples/wan21-i2v-14b-streamed.graft` (I2V 14B with a 10 GB VRAM budget),
  `examples/wan21-flf2v-14b.graft`, `examples/wan22-i2v-a14b-4-step.graft`, `examples/wan22-ti2v-5b-image-to-video.graft`.

## LoRA

- One Load LoRA per expert: a Wan 2.2 A14B distillation pair (lightx2v's 4-step LoRAs, high noise and low noise) puts
  each file on its own expert. With the 4-step LoRAs: 4 steps, CFG 1 (`cfg` and `cfg_2`), Euler, the file's shift;
  the hand-off splits the steps 2 + 2.
- lightx2v's files also carry `diff_m` (an offset of each block's modulation parameter) and, in some A14B low-noise
  files, the Wan 2.1 image branch (`k_img`, `v_img`, `img_emb`). Neither is applied: the modulation offsets are
  parameters, not modules, and the A14B experts have no image branch. The LoRA log line counts them under "not
  applied"; every other adapter must match or the LoRA is refused with a report.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: the Wan reference models take an asset's pictures (each page says how many), Fun Control one picture. The prompt says what the asset is called and describes it at the first mention, because these models have no names for pictures.

## Limits

- Wan VACE, Fun, S2V and Animate files are refused by Load Wan with a pointer to their own nodes.
- An odd latent side is padded and cropped back; sides must be multiples of 16 (wan21) or 32 (wan22).
- TI2V 5B: decoding 81 frames of 1280x704 in one piece needs about 11.7 GB. With less free the clip is decoded in tiles; no seam was visible on
  a card limited to 12 GB, and the clip differs a little from the one of a 24 GB card.
- No inpainting.

## Measured for 0.1.0

T2V 1.3B in bf16, I2V A14B as Q4_K_M GGUF, TI2V 5B as Q8_0 GGUF, umT5-XXL in fp8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [Wan 2.1 first and last frame to video](../../assets/templates/wan21-first-last-frame.graft) | 1280x720, 33 frames | 566 s (547 s)\* | 21.8 GB | – | – |
| [Wan 2.1 image to video](../../assets/templates/wan21-image-to-video.graft) | 832x480, 33 frames | 211 s (194 s)\* | 18.5 GB | – | – |
| [Wan 2.1 text to video](../../assets/templates/wan21-text-to-video.graft) | 832x480, 33 frames | 39 s (31 s)\* | 8.1 GB | 38 s, 4.3 GB\* | 39 s, 5.6 GB\* |
| [Wan 2.1 video to video](../../assets/templates/wan21-video-to-video.graft) | 832x480, 33 frames | 38 s (31 s)\* | 8.2 GB | – | – |
| [Wan 2.2 A14B image to video, 4 steps](../../assets/templates/wan22-image-to-video-a14b-4-step.graft) | 832x480, 81 frames | 79 s (63 s)\* | 18.3 GB | 76 s, 11.9 GB, 40 dB\* | – |
| [Wan 2.2 A14B text to video](../../assets/templates/wan22-text-to-video-a14b.graft) | 832x480, 33 frames | 313 s (303 s)\* | 14.5 GB | – | – |
| [Wan 2.2 TI2V 5B image to video](../../assets/templates/wan22-ti2v-image-to-video.graft) | 1280x704, 81 frames | 134 s (116 s)\* | 19.4 GB | 143 s, 11.4 GB, 40 dB\* | – |
| [Wan 2.1 first and last frame to video, 832x480](../../examples/wan21-flf2v-14b.graft) | 832x480, 33 frames | 192 s (184 s)\* | 18.5 GB | – | – |
| [Wan 2.1 image to video for small cards](../../examples/wan21-i2v-14b-streamed.graft) | 832x480, 33 frames | 205 s (195 s)\* | 15.7 GB | – | – |
| [Wan 2.1 text to video, fixed seed](../../examples/wan21-t2v-1.3b.graft) | 832x480, 33 frames | 38 s (31 s)\* | 8.1 GB | – | – |
| [Wan 2.2 A14B image to video, 4 steps, 2 seconds](../../examples/wan22-i2v-a14b-4-step.graft) | 832x480, 33 frames | 33 s (25 s)\* | 18.3 GB | – | – |
| [Wan 2.2 TI2V 5B image to video, 2 seconds](../../examples/wan22-ti2v-5b-image-to-video.graft) | 1280x704, 41 frames | 62 s (53 s)\* | 19.0 GB | – | – |

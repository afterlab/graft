# MiniMax H3 and H3-Image

Arch ids `h3` (video with sound) and `h3_image` (pictures). Code: `graft_core/families/h3` and `families/h3_image`; sources
and licence in `families/h3/configs/minimax_h3/SOURCE.md` (diffusers, Apache-2.0).

## VAEs

| File (placeholder name) | Arch | What it is |
|---|---|---|
| `h3-video-vae.safetensors` (fp16; an int8 variant exists) | `h3` | video VAE: causal 3-D encoder, 36-layer ViT decoder, 24 channels, /16 in space, `17n+5` -> `5n+2` frames |
| `h3-video-vae-24l.safetensors` (fp16, int8) | `h3` | the same encoder and latent space with a 24-layer decoder (`decoder.blocks.*`, no mask token): a lighter drop-in decoder for H3 video latents |
| `h3-audio-vae.safetensors` (fp32) | `h3` | audio VAE: 32 kHz, 40 latents/s, DAC-style encoder, BigVGAN decoder, mono network run once per stereo channel |
| `h3-image-vae.safetensors` (fp16) | `h3_image` | H3-Image VAE: the video encoder (bit-identical weights) run over one frame, 24-layer 2-D ViT decoder |

- Nodes: `LoadVAE` detects all four by their tensors; `VAEEncode` / `VAEDecode` serve the H3-Image VAE and encode single
  frames with the video VAE; the video and audio nodes of the video and audio pipelines dispatch to the same VAE ids
  (`h3_video`, `h3_audio`, `h3_image`).
- Defaults: spatial tiling on (256 px tiles, 64 px minimum overlap), because upstream ships tiled outputs; a tile size
  set on the node replaces it. Decoder projections run in bf16 (fp32 when asked), the encoder, norms and residual
  stream in fp32; the audio VAE always runs in fp32 (bf16 is audibly worse upstream).
- Pixels are ImageNet-normalised inside the VAE; latents are normalised with the per-channel statistics in the file's
  metadata. The H3-Image file has none; it uses the video VAE's (same encoder, normalised latents measured at mean 0.01,
  std 0.99 on a test picture).
- Keyframes and visual references are encoded the released way (`video_vae.encode_condition`): the posterior sampled
  with seed 42 and rounded to fp16. Plain encodes use the posterior mean.
- Audio latents: `[B, 64, L]`, channels 0-31 the left channel, 32-63 the right (channel-major, as the DiT's audio rows).
  Mono input is upmixed by repeating the channel; other rates are resampled to 32 kHz.
- Limits: the int8 files load once the quantised-weights support lands (their key layout is already checked); a video
  shorter than `17n+5` frames is padded with its last frame to whole 17-frame clips.
- Watermark: none upstream, none added.

## Text encoder

| File (placeholder name) | Families | What it is |
|---|---|---|
| `h3-text-encoder.safetensors` (nvfp4 + AWQ input scales, int8 embeddings, 15.7 GB) | `h3`, `h3_image` | Qwen3-VL-32B cut after decoder layer 50, no final norm, vision tower kept |

- Nodes: `LoadTextEncoder` (family `h3` or `h3_image`; a full 64-layer Qwen3-VL-32B file works too and is built to 50
  layers), then `TextEncodeMiniMaxH3` / `TextEncodeMiniMaxH3Image` -> `Conditioning<h3>` / `Conditioning<h3_image>`
  (one entry, `[1, tokens, 5120]` bf16).
- Recipe (`families/h3/text.py`, as diffusers' H3 text steps): the prompt as written, no chat template, no special tokens,
  no padding, `hidden_states[50]` (the output of layer 49, unnormalised). Prompt-weight markup is removed and runs of
  whitespace become one space, as for every decoder-LLM encoder in Graft. No negative prompt: both models are
  guidance-distilled.
- Tokenizer: the vendored Qwen3-VL one. It gives the release tokenizer's ids for every prompt except ones that contain
  the 7 tags the release adds as special tokens (`<d>`, `</d>`, `<|cutoff|>`, `<|lyrics_start|>`, `<|lyrics_end|>`,
  `<|caption_start|>`, `<|caption_end|>`); the encode node warns when a prompt contains one.
- Memory: the encoder needs about 16 GB on the card. Set `residency` on LoadTextEncoder to `unload_after_use` so it
  leaves before the DiT loads; the encode output is cached on disk, so it only loads again when a prompt changes.
  `device = cpu` or `stream` run it on smaller cards (slow).
- Limits: image and video inputs to the encoder (keyframe and reference vision blocks) are not wired yet.

## Timestep modulation (pruned files)

The published quantised DiT files are "pruned": the timestep MLP is replaced by one table `adaln_t_table` `[1025, 8]` and
every AdaLN projection is `[out, 8]` instead of `[out, 2688]` (`families/minimax_dit/adaln.py`). Rule: the timestep is
`t = 1 - sigma` in `[0, 1]`, table row `i` is `t = i / 1024`, values in between are interpolated linearly, and the row
takes the place of `silu(temb)`, so a block's parameters are `W @ row + bias`. The full (unpruned) layout runs through
the same projection with the time embedder.


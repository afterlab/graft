# Graft HunyuanVideo

HunyuanVideo 1.5 (8.3B dual-stream DiT) text to video and image to video at 480p and 720p, on the core pack's sampler, LoRA
and video VAE nodes. Port of the diffusers implementation (Apache-2.0, see SOURCE.md).

## Files

| Part | Format | Node |
|---|---|---|
| Transformer: 480p / 720p, T2V / I2V, cfg-distilled, 480p I2V step-distilled | single file, bf16 / fp16 / scaled fp8 (Comfy-Org split files) | Load HunyuanVideo 1.5 model |
| VAE (32 channels, 16x space, 4x time) | single file, fp16 | Load VAE (core) |
| Qwen2.5-VL-7B text encoder (the Qwen-Image file) | bf16 / fp8 | Load HunyuanVideo 1.5 text encoder |
| byT5-small glyph encoder (Glyph-SDXL-v2) | fp16 | Load HunyuanVideo 1.5 glyph encoder |
| SigLIP so400m-patch14-384 (I2V) | fp16 | Image to video (HunyuanVideo 1.5) |

## Nodes

- **Load HunyuanVideo 1.5 model**: the variant comes from the file's metadata or name (override with `variant`); it sets the
  flow shift. MeanFlow files (the step-distilled I2V release) get a sampler hook that passes the next sigma.
- **Load HunyuanVideo 1.5 text encoder** / **glyph encoder**, **Text encode (HunyuanVideo 1.5)**: the release's system turn,
  layer 26 of Qwen2.5-VL, quoted text through byT5.
- **Empty latent (HunyuanVideo 1.5)**: 32 x (length - 1) / 4 + 1 x H / 16 x W / 16, 24 fps.
- **Image to video (HunyuanVideo 1.5)**: start image into the first condition frame (VAE) and 729 SigLIP tokens.
- Decode with **VAE decode video** (spatial 256 px tiles by default, overlapping 16-latent time tiles for long clips).

## Defaults (the release's)

| Variant | Shift | CFG | Steps |
|---|---|---|---|
| 480p T2V / I2V | 5 | 6 | 50 |
| 480p cfg-distilled | 5 | 1 | 50 |
| 720p T2V | 9 | 6 | 50 |
| 720p I2V | 7 | 6 | 50 |
| 720p I2V cfg-distilled | 7 | 1 | 50 |
| 480p I2V step-distilled | 7 | 1 | 8 to 12 |

Sizes: 848x480 (480p), 1280x720 (720p); lengths 4n+1 (121 frames is the release's default, 49 in the examples).

## Limits

- Attention is SDPA (the release's SSTA sparse attention is not ported).
- The glyph encoder's added colour and font tokens are not installed; quoted plain text encodes as the release does.
- No super-resolution (720p / 1080p) stage and no templates in this pack; LoRA files load under the network's module names
  and their ComfyUI forms.
- Examples: `examples/hunyuan-video15-t2v.graft`, `examples/hunyuan-video15-i2v.graft` (pick a start image).

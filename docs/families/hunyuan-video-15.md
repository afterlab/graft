# HunyuanVideo 1.5

Tencent's 8.3B dual-stream video DiT: text to video and image to video at 480p and 720p, and the release's 720p and 1080p
super-resolution stage. Pack `graft-hunyuan-video` (family `hunyuan_video15`); sampling, LoRA and decoding run on the
core nodes. The model code is a port of diffusers (Apache-2.0); the super-resolution stage is written from the technical
report and the file layout (`python/plugins/graft-hunyuan-video/SOURCE.md`). The full reference is
the [pack README](../../python/plugins/graft-hunyuan-video/README.md).

## Files

| Role | Format | Node |
|---|---|---|
| Transformer: 480p / 720p, T2V / I2V, cfg-distilled, 480p I2V step-distilled | single file, bf16, fp16 or scaled fp8 | Load HunyuanVideo 1.5 model |
| Super-resolution transformer, 720p / 1080p distilled | single file, fp16 or scaled fp8 | Load HunyuanVideo 1.5 model |
| Latent upsampler, 720p / 1080p | single file, fp32 | Latent upsample (HunyuanVideo 1.5) |
| VAE (32 channels, 16x in space, 4x in time) | fp16 | Load VAE |
| Qwen2.5-VL-7B text encoder (the Qwen-Image file) | bf16 or fp8 | Load HunyuanVideo 1.5 text encoder |
| byT5-small glyph encoder | fp16 | Load HunyuanVideo 1.5 glyph encoder |
| SigLIP so400m (image to video) | fp16 | Image to video (HunyuanVideo 1.5) |

## Nodes

Load HunyuanVideo 1.5 model (the variant, and with it the flow shift, comes from the file), the text and glyph encoders,
Text encode (HunyuanVideo 1.5) (quoted text goes through byT5), Empty latent (HunyuanVideo 1.5), Image to video
(HunyuanVideo 1.5), Latent upsample and Super-resolution (HunyuanVideo 1.5). Decode with VAE decode video.

## Defaults

| Variant | Shift | CFG | Steps |
|---|---|---|---|
| 480p T2V / I2V | 5 | 6 | 50 |
| 480p cfg-distilled | 5 | 1 | 50 |
| 720p T2V | 9 | 6 | 50 |
| 720p I2V (cfg-distilled: CFG 1) | 7 | 6 | 50 |
| 480p I2V step-distilled | 7 | 1 | 8 to 12 |
| 720p / 1080p super-resolution, distilled | 2 | 1 | 6 / 8 |

Sizes 848x480 and 1280x720, lengths 4n+1 frames (121 is the release's default, 49 in the examples), 24 fps.

## Workflows

Examples in the pack: `hunyuan-video15-t2v`, `hunyuan-video15-i2v` (starts from a shipped picture of a fox) and `hunyuan-video15-t2v-sr`
(480p, then 720p super-resolution). Templates: text to video, image to video, text to video enlarged to 720p,
video to video.

## Limits on a 24 GB card

- The transformer is about 8 GB as fp8 and 17 GB as bf16; the text encoder (about 8 GB as fp8) is unloaded after the
  prompt in the examples, so a 480p or 720p pass fits.
- The super-resolution pass loads its own transformer: the example unloads the first one before it. 1080p decodes in
  spatial tiles (256 px by default) and overlapping time tiles for long clips.
- Attention is SDPA; the release's sparse attention (SSTA) is not ported, so long 720p clips are slower than upstream.
- The super-resolution stage follows the report, not upstream code. The 720p stage is checked with the released weights;
  the 1080p stage has only been checked on its layout.
- 720p super-resolution draws fine detail anew: fur and bark gain texture, but small lettering in the 480p clip can turn
  into scribble. Keep text large in the frame, or use the 480p clip.
- Video to video at denoise 0.6 keeps clips photographic: it changes who or what is in them well, but a drawn or painted
  look hardly takes.

## Licence and watermark

The code is Apache-2.0. The weights are under the Tencent Hunyuan community licence that comes with them (read it before
use); Graft never bundles them. The diffusers pipelines this pack follows apply no watermark, so Graft adds none.

## Measured for 0.1.0

Transformers and text encoder in fp8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [HunyuanVideo 1.5 image to video](../../assets/templates/hunyuan-video15-image-to-video.graft) | 848x480, 49 frames | 44 s (23 s)\* | 18.1 GB | – |
| [HunyuanVideo 1.5 text to video](../../assets/templates/hunyuan-video15-text-to-video.graft) | 848x480, 49 frames | 154 s (138 s)\* | 17.2 GB | 159 s, 10.8 GB\* |
| [HunyuanVideo 1.5 text to video, enlarged to 720p](../../assets/templates/hunyuan-video15-text-to-video-sr.graft) | 1280x720, 49 frames | 231 s (194 s)\* | 17.3 GB | – |
| [HunyuanVideo 1.5 video to video](../../assets/templates/hunyuan-video15-video-to-video.graft) | 848x480, 49 frames | 163 s (138 s)\* | 17.3 GB | – |
| [HunyuanVideo 1.5 image to video, fixed seed](../../python/plugins/graft-hunyuan-video/examples/hunyuan-video15-i2v.graft) | 848x480, 49 frames | 39 s (23 s)\* | 18.1 GB | – |
| [HunyuanVideo 1.5 text to video, 20 steps](../../python/plugins/graft-hunyuan-video/examples/hunyuan-video15-t2v.graft) | 848x480, 49 frames | 72 s (55 s)\* | 17.2 GB | – |
| [HunyuanVideo 1.5 text to video, enlarged to 720p, 20 steps](../../python/plugins/graft-hunyuan-video/examples/hunyuan-video15-t2v-sr.graft) | 1280x720, 49 frames | 177 s (111 s)\* | 17.3 GB | – |

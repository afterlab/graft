# SeedVR2

One-step image and video restoration and upscaling (ByteDance-Seed SeedVR2, Apache-2.0). The input is resized to the
target size, encoded by SeedVR2's causal video VAE, and a window-attention transformer predicts the clean latent from noise
in a single step, conditioned on the encoded input. The result is decoded and its colours are pulled back to the input's.

## Files

| What | Kind / arch | Declared download (Comfy-Org/SeedVR2) |
| --- | --- | --- |
| Transformer 3B | `diffusion_model` / `seedvr2` (subtype 3b) | `seedvr2-3b-fp8` (3.4 GB), `seedvr2-3b-fp16` (6.8 GB) |
| Transformer 7B, 7B sharp | `diffusion_model` / `seedvr2` (subtype 7b) | `seedvr2-7b-fp8`, `seedvr2-7b-sharp-fp8` (8.2 GB each) |
| Video VAE | `vae` / `seedvr2` | `seedvr2-vae` (0.5 GB) |

The transformer files must carry the release's text embeddings (`positive_conditioning`, `negative_conditioning`), as
the repackaged single files do; the release's own `.pth` pickles are not read. The int8 ConvRot, nvfp4 and mxfp8 files of
the same repository load through the quantised-weights loader and keep their storage; fp8 linears are cast per call.

Graft offers these files on the nodes that miss them. Start with the 3B in fp8; the 7B gives more detail and needs more memory.

## Workflows

- Template **SeedVR2 restore and upscale a picture** (`assets/templates/seedvr2-upscale.graft`): 2x with the 3B model, the scale and the
  model on the workflow's interface.
- `python/plugins/graft-restore/examples/seedvr2-upscale-image.graft`: 2x beside a plain bicubic 2x, to compare.
- `python/plugins/graft-restore/examples/seedvr2-upscale-video.graft`: 16 frames of a clip at 480 px, 2x, with its sound.

## Nodes

- **Load SeedVR2 model** (`LoadSeedVR2Model`), **Load SeedVR2 VAE** (`LoadSeedVR2VAE`): `dtype` auto = bf16 on a GPU (the
  release's precision), fp32 on a CPU-only machine.
- **SeedVR2 upscale image** (`SeedVR2Upscale`): every image of a batch is a separate one-frame clip.
- **SeedVR2 upscale video** (`SeedVR2UpscaleVideo`): frames in batches of `batch_frames` (default 33), consecutive batches
  overlap by `overlap` frames (default 4) and are cross-faded; fps and audio are kept.

Shared inputs: `scale` (default 2) or `resolution` (short side in px; 0 = use scale), `seed`, `color_fix` (wavelet,
the release's; adain; none). Advanced: `tile_size` / `tile_overlap` (VAE tiles in output px for frames larger than the
tile, default 1024 / 128; smaller tiles are taken by themselves when the card cannot hold this size), `input_noise` (noise mixed into the encoded input; 0 as the release), `guidance` (CFG against
the release's negative embedding; 1 = off, one pass).

## Defaults and limits

- One step at t = 1000, guidance 1, no input noise, wavelet colour fix: the release's inference settings.
- Sizes are padded to a multiple of 16 and cropped back (the release crops the input instead). Clips are padded to
  1 + 4n frames by repeating the last frame; the padding is dropped from the result.
- Memory: the transformer's window attention keeps its cost about linear in the number of pixels; the VAE is the peak
  for large frames and for clips. Frames up to `tile_size` are processed whole when the card can hold them; otherwise the node
  picks the largest tiles that fit and says so in the log. Tiling changes the result slightly (group norms and the VAE's attention
  see one tile); no seams were visible in the checks below. The transformer leaves the card for the decode when the VAE needs the room.
- A model that does not fit streams from system memory: the 7B in fp8 gave the same picture, bit for bit, with a 6 GB budget.
- Temporal batches restart the VAE's causal state, and the overlap is cross-faded. Over those frames fine detail is a little softer
  (measurable, hard to see at normal size). A larger `batch_frames` makes fewer joins for more memory.
- The whole clip is held in memory, so keep long or very large clips to a range.

## Measured

On an RTX 4090 (24 GB). Time is the upscale node alone, with its files already read once; memory is the peak of Graft's worker on the card.

| Run | Time | Memory | With a 12 GB budget |
| --- | --- | --- | --- |
| 3B fp8, a picture 512 to 1024 px | 1.3 s (2.3 s the first time) | 7.4 GB | 1.3 s, 7.4 GB |
| 3B fp8, a picture 1024 to 2048 px, in 1024 px tiles | 6.8 s | 7.5 GB | not run |
| 7B fp8, a picture 512 to 1024 px | 1.7 s | 11.7 GB | 3.2 s the first time, 11.9 GB |
| 3B fp8, 16 frames 480x480 to 960x960 | 10.0 s | 20.8 GB | 19.7 s, 12.0 GB, in 768 px tiles |
| 3B fp8, 45 frames 320x192 to 640x384, two batches | 7.3 s | 9.8 GB | not run |

With a 6 GB budget the 7B made the same 1024 px picture in 2.0 s with a peak of 4.0 GB. The budgets were set on the 24 GB card; a real
12 GB card was not tried, and there the desktop takes a part of the memory too. The 7B sharp and the other storage types were not run.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [SeedVR2 restore and upscale a picture](../../assets/templates/seedvr2-upscale.graft) | 1280x720 | 2.1 s | – | 2.1 s | 2.1 s |
| [SeedVR2 restore and upscale a clip 2x](../../python/plugins/graft-restore/examples/seedvr2-upscale-video.graft) | 960x960, 16 frames | 11 s | 20.4 GB | – | – |
| [SeedVR2 restore and upscale a picture 2x](../../python/plugins/graft-restore/examples/seedvr2-upscale-image.graft) | 1024x1024 | 2.1 s | – | – | – |

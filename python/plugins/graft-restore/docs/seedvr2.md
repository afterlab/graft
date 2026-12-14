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

## Nodes

- **Load SeedVR2 model** (`LoadSeedVR2Model`), **Load SeedVR2 VAE** (`LoadSeedVR2VAE`): `dtype` auto = bf16 on a GPU (the
  release's precision), fp32 on a CPU-only machine.
- **SeedVR2 upscale image** (`SeedVR2Upscale`): every image of a batch is a separate one-frame clip.
- **SeedVR2 upscale video** (`SeedVR2UpscaleVideo`): frames in batches of `batch_frames` (default 33), consecutive batches
  overlap by `overlap` frames (default 4) and are cross-faded; fps and audio are kept.

Shared inputs: `scale` (default 2) or `resolution` (short side in px; 0 = use scale), `seed`, `color_fix` (wavelet,
the release's; adain; none). Advanced: `tile_size` / `tile_overlap` (VAE tiles in output px for frames larger than the
tile, default 1024 / 128), `input_noise` (noise mixed into the encoded input; 0 as the release), `guidance` (CFG against
the release's negative embedding; 1 = off, one pass).

## Defaults and limits

- One step at t = 1000, guidance 1, no input noise, wavelet colour fix: the release's inference settings.
- Sizes are padded to a multiple of 16 and cropped back (the release crops the input instead). Clips are padded to
  1 + 4n frames by repeating the last frame; the padding is dropped from the result.
- Memory: the transformer's window attention keeps its cost about linear in the number of pixels; the VAE is the peak
  for large frames, hence the tiles. VAE tiling changes the result slightly (group norms and the VAE's attention see one
  tile); frames up to the tile size are processed whole. The 7B in fp8 runs with sequential offload on smaller cards.
- Temporal batches restart the VAE's causal state; the overlap cross-fade hides the seam, a larger `batch_frames` gives
  more temporal consistency for more memory.

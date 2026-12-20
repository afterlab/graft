# RelayVSR

Streaming video super-resolution, 4x or 2x, in the restoration pack (`graft.restore`). A large model and a small one
share the work: the reference model (Wan 2.2 TI2V-5B adapted for super-resolution) makes one reference latent frame in
one step every `window - 1` frames and at the last frame, and the decoder (a 10-block grouped-query network of about
32 M parameters) reconstructs every frame from the frame itself, its predecessor and the two references around it. The
references keep detail and colour steady across the clip, which also damps the flicker generated video tends to have.

## Files

| File | Folder | Size | What |
| --- | --- | --- | --- |
| `relayvsr_x4_int8_convrot.safetensors` | `diffusion_models` | 5.2 GB | x4 reference model (int8 ConvRot linears, prompt embedding included) |
| `relayvsr_flash_vae_x4_fp32.safetensors` | `vae` | 128 MB | x4 decoder |
| `relayvsr_x2_lightx2v_int8_convrot.safetensors` | `diffusion_models` | 5.2 GB | native x2 reference model (lightx2v/RelayVSR_X2) |
| `relayvsr_flash_vae_x2_fp32.safetensors` | `vae` | 128 MB | x2 decoder |

All four are declared downloads (Comfy-Org/RelayVSR, Apache-2.0). The release's own files (kopper/RelayVSR
`wan.safetensors` / `flash.safetensors`, lightx2v/RelayVSR_X2 `wan_x2` / `flash_x2`, bf16, diffusers names) load too.
The model and the decoder must have the same scale; the x2 and x4 decoders have the same shapes and are told apart by
their metadata (or an `x2` in the file name).

## Nodes

- **Load RelayVSR model** (`LoadRelayVSRModel`): the reference model; int8 layers keep their storage, auto computes in bf16
  on a GPU (the release's precision).
- **Load RelayVSR decoder** (`LoadRelayVSRDecoder`).
- **RelayVSR upscale video** (`RelayVSRUpscaleVideo`): `window` (16: a reference every 15 frames; larger leaves more frames
  to the decoder alone), `seed` (the reference noise), `scale` (0 = native; a smaller factor resizes the native result).
  Advanced: **Window blend** (`blend_frames`, 4) fades fine texture from the old reference to the new one over that many frames; 0 is the
  release, where texture can jump at each reference. Frame rate and audio are kept.

## Defaults and limits

- One flow step at t = 1000 with the stored prompt, no CFG, as the release.
- Inputs are padded to 8 px (x4) or 16 px (x2) and cropped back. The reference model attends to the last 4 reference
  frames in a 22 x 40 token window (176 x 320 input px at x4), the decoder to its window's two references and the
  previous frame in 48 x 48 and 24 x 24 token windows; large frames cost linearly, not quadratically.
- The 2x model leaves a faint 16 px grid on flat areas (less than 1 step of 255). It was not seen at 4x.
- The clip is held in memory (frames in, frames out): load it with Load video in memory mode and keep long or very
  large clips to a range.
- What the card needs grows with the size of a frame. The template's 81 frames from 640x384 to 2560x1536 take 13.9 GB, and run with a
  card limited to 12 GB after one retry (42 s instead of 40). With 8 GB they do not fit, and the run stops with a message that says so: use a
  clip with smaller frames.
- The model files have the layout of Wan 2.2 TI2V-5B and one part more. Graft tells them apart by that part, so the RelayVSR loader
  lists only RelayVSR files and the Wan loaders do not take them.

## Workflows

- Template **RelayVSR video upscale** (`assets/templates/relayvsr-video-upscale.graft`): 4x; for 2x pick the x2 model and the x2 decoder.
- `python/plugins/graft-restore/examples/relayvsr-upscale-video-x4.graft`: 16 frames at 320 x 240 to 1280 x 960.

## Measured

On an RTX 4090 (24 GB). Time is the upscale node alone; memory is the peak of Graft's worker on the card.

| Run | Time | Memory | With a 12 GB budget |
| --- | --- | --- | --- |
| 4x, 16 frames 320x240 to 1280x960 | 2.9 s | 7.6 GB | not run |
| 4x, 46 frames 320x192 to 1280x768 | 3.1 s | 7.5 GB | 3.6 s, 7.5 GB |
| 2x, 46 frames 320x192 to 640x384 | 1.0 s | 6.0 GB | 1.0 s, 6.0 GB |

Detail runs smoothly through the window ends with the default Window blend. With a 6 GB budget the 4x clip first ran out of memory,
then finished by itself with the model streamed from system memory, in 4.1 s and with the same frames, bit for bit. The budgets were
set on the 24 GB card; a smaller card was not tried.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [RelayVSR video upscale](../../assets/templates/relayvsr-video-upscale.graft) | 2560x1536, 81 frames | 40 s | 13.9 GB | 42 s, 12.0 GB |
| [RelayVSR video upscale 4x, 16 frames](../../python/plugins/graft-restore/examples/relayvsr-upscale-video-x4.graft) | 1280x960, 16 frames | 3.2 s | – | – |

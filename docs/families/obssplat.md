# ObsSplat

Arch id `obssplat` (space-time video super-resolution: x2 to x8 in space, x1 to x8 in time). Weights: LatrixLabs/obs-splat (`obssplat.safetensors`), Apache-2.0, not gated.
Code: `python/plugins/graft-restore/src/graft_restore/obssplat`; sources in `obssplat/SOURCE.md` (Apache-2.0, `LICENSE-obssplat` in the pack).
Template: `assets/templates/obssplat-upscale-video.graft`; example: `python/plugins/graft-restore/examples/obssplat-upscale-video-x8.graft`.

ObsSplat renders every output frame from the input frames around its instant instead of generating it. RAFT optical flow and an RVRT-128
encoder with IART alignment give each input pixel a B-spline trajectory through the clip, a visibility and a payload; the pixels are splatted
in float32 onto the x4 grid at the target instant, the sources are fused as a set, and a FiLM decoder (conditioned on the instant and, when
known, the exposure) makes the frame. x2 is the bicubic reduction of the x4 grid, x6 and x8 a learned scale head on top of it. Frames between
input frames (time above 1) come from the same trajectories, so motion is interpolated, not blended.

## Files

| File | Folder | Size | What |
| --- | --- | --- | --- |
| `obssplat.safetensors` | `diffusion_models` | 81 MB | the model, 20.2 M parameters, fp32; format `obssplat` v1 with its configuration in the metadata |
| `*.lora.safetensors` | `loras` | small | optional LoRA adapters of the release's `obssplat_lora` format |

- The model is a declared download (Models, pinned to one revision of the release); no access request is needed.
- Only the release's own file format loads: a file without `format: obssplat`, of another format version, with a configuration Graft
  does not know, or whose configuration and tensors disagree, is refused with a sentence that says which.
- A LoRA adapter has to be made for the same configuration as the model; it is merged into the weights in float32 when the model loads
  (a model with an adapter is cached as a model of its own).

## Nodes

- **Load ObsSplat model** (`LoadObsSplatModel`): reads the file; the weights stay float32.
- **ObsSplat upscale video** (`ObsSplatUpscaleVideo`): `scale` 2, 4, 6 or 8; `time` 1 to 8 (T frames give (T - 1) x time + 1
  frames, at the frame rate x time); `scene_cuts` auto, on or off (auto: on when time is above 1); `tile` (0: sized from the free card
  memory). Advanced: **Region** (`roi`: x0, y0, x1, y1 as fractions or input pixels; the output is the region x scale), **LoRA** and
  its strength, `exposure` (the part of the frame interval the shutter was open, 0 = unknown). The sound is kept.
- On a GPU the encoder, heads, fusion and decoder compute in bf16 and the geometry and the splat in strict float32, as the release does.
  Strict float32 (no TF32) is switched on for the node's call only and the previous settings are restored after it, so other models of
  the same worker keep theirs.

## Defaults and limits

- Long clips go through in windows of 20 frames (16 owned, 2 of context on each side); the run shows progress per chunk of frames and
  can be cancelled between them.
- Large frames go through in overlapping tiles (32 px overlap, 16 px of context, blended with linear ramps). The tile is the largest
  of 448, 384, 320, 256, 192 and 128 input pixels that fits the free card memory, after the buffer the output frames are stitched in is
  counted; when a tile still does not fit, the next smaller one is tried.
- A scene cut is a jump in the luma of small thumbnails well above the clip's usual change. The frames on each side of a cut are held
  (the last frame of one shot, then the first of the next) instead of being interpolated across it.
- The clip is held in memory (frames in, frames out): load it with Load video in memory mode and keep long or very large clips to a range.
- Upscaled text and faces are a reconstruction from what the frames saw, not a recording.
- Not included: the release's Triton, Gluon and CPU kernels, CUDA graphs, its fine-tuning, command line and video reader and writer.
- The example clip `examples/input/gopro-plate.mp4` is from the GoPro dataset's test split (CC BY 4.0; `examples/input/gopro-plate.txt`).

## Checked with the real file

- The release's GoPro plate clip (240x136, 60 frames) at x8 to 1920x1088. The README's ObsSplat crop of the licence plate was found in
  frame 44 of our output (normalised correlation 0.9987); the same region of our frame is 39.0 dB PSNR-Y from the published crop. Against
  the published ground-truth crop it is 30.7 dB, and the published crop itself is 32.0 dB. The release's own code (its pure-PyTorch
  backend on the card) on the same decoded frames gives the same 30.7 dB, so the gap comes from rebuilding the crop (an integer box on
  the 720p frame, enlarged again), not from the port: its frames and ours differ by 0.125 of a level on average, 87.5 % of the values are
  equal and 99.97 % within one level. The plate reads as it does in the published crop (the digits sharp, the Hangul syllable misshapen in the same way).
- The template (x4, time x2) on the 81-frame 832x480 dance clip with sound (`dance-drums.mp4` of graft-media): 161 frames at
  3328x1920 and 32 fps, the sound passed on unchanged. It ran in 320 px tiles (the size the node picked from the free card memory), at a peak of 12.4 GB. On its first 21 frames with the same tile, the release's own code and ours differ by 0.09 of a level on average (90.9 % of the values equal, 99.95 % within one level); the few larger differences are on the moving dancer in the frames between input frames, not at the tile seams. The release's automatic tile ran out of memory on the whole clip on the same card.
- On tiny random weights the network (flows, features, renders at x2, x4, x6 and x8, with and without exposure, and a 24-frame clip at
  time x2 through two windows) equals the release's own pure-PyTorch code (tests in `python/plugins/graft-restore/tests/test_obssplat.py`).

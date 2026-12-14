# Frame interpolation (RIFE and FILM)

One node, `InterpolateFrames` (Video category, plugin `graft.media`, code in `graft_media/interp/`): it adds frames between the frames
of a `Video` and returns a `Video` at the new frame rate, which Save video clip and Save video write as they are. Audio passes through unchanged.

## Files

Weights kind `frame_interp` (model folder `frame_interpolation`). The network is told apart by its tensor names and sized from its
tensors, so one input covers every file; there is no model-name list to keep in step.

| File (placeholder name) | Network | Notes |
|---|---|---|
| `rife-4.25.safetensors`, `rife-4.26.safetensors` | RIFE IFNet, five flow blocks | the standard files; 4.26 has the same layout |
| `rife-4.25-heavy.safetensors`, `rife-4.26-heavy.safetensors` | RIFE, wider blocks (4.26 heavy also a larger feature encoder) | slower, a little sharper |
| `rife-4.25-lite.safetensors` | RIFE, narrower blocks | fastest |
| `film.safetensors` (fp16) | FILM | designed for large motion; slower and heavier than RIFE standard |

Code: RIFE from the Practical-RIFE description (MIT), FILM from the Google Research FILM description (Apache-2.0); neither is vendored.

## Node

- `multiplier` (1 to 16, default 2): output rate = input rate x multiplier; the frames between a pair are computed at their own time
  (a x4 has the 0.25, 0.5 and 0.75 frames), not by repeated halving.
- `target_fps` (advanced, 0 = use the multiplier): place frames at the exact times of this rate instead, for example 24 to 60.
- `scene_change_threshold` (default 0.3, 0 = off): the mean difference of 64x64 thumbnails above which two neighbouring frames are
  a cut; the frames in between repeat the nearer source frame rather than a blend.
- Output length is `(frames - 1) x multiplier + 1` frames. Sides are padded (edge repeat) to a multiple of 64 and cropped back.
- fp16 on a GPU, fp32 on the CPU; a pair at a time (up to four timesteps per call), so memory is bounded by one frame pair.
- Limits: needs at least two frames; the Video's frames must be loaded; very large frames use the memory of one pair of networks'
  feature maps (FILM most).

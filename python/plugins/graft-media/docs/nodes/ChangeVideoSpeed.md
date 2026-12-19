# Change video speed

Play a video faster (above 1) or slower (below 1) at the same frame rate: frames are dropped or repeated, or blended with smooth_slow for slow motion. Audio is resampled with the picture (its pitch follows) or dropped.

## Inputs

- **video** (`Video`)
- **speed** (`Float`, default 2.0): 2 = twice as fast, 0.5 = half speed.
- **smooth_slow** (`Bool`, default false): Blend neighbouring frames when slowing down instead of repeating them.
- **audio** (`String`, default follow)

## Outputs

- **video** (`Video`)
- **frame_count** (`Int`)

Node type `graft.media@1.0/ChangeVideoSpeed`, category `video`.

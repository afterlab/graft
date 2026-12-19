# Video length

Frame count for a duration (or a frame count) rounded to a video family's frames rule (Wan 4n+1, LTX 8n+1, H3 17n+5), with the latent frames it makes and its length in seconds.

## Inputs

- **arch** (`String`, default wan21): The video family's architecture id (wan21, wan22, ltx2, h3, ...).
- **mode** (`String`, default seconds)
- **seconds** (`Float`, default 5.0): Length of the clip in seconds.
- **frames** (`Int`, default 81)
- **FPS** (`Float`, default 16.0)
- **rounding** (`String`, default nearest)

## Outputs

- **frames** (`Int`)
- **latent_frames** (`Int`)
- **seconds** (`Float`)

Node type `graft.core@1.0/VideoLength`, category `video`.

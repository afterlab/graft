# Resample frame rate

Change a clip's frame rate by dropping or repeating frames (no interpolation; Interpolate frames makes new ones). The duration stays the same; the audio is kept and fitted to the new frame count.

## Inputs

- **video** (`Video`)
- **FPS** (`Float`, default 24.0)

## Outputs

- **video** (`Video`)
- **frame_count** (`Int`)

Node type `graft.core@1.0/ResampleFps`, category `video`.

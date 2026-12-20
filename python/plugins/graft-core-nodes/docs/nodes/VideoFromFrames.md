# Video from frames

Make a Video value from an image batch (one frame per image) at the given frame rate, with optional audio. The audio is cut or padded with silence to the clip's length by sample count (its own sample rate is kept).

## Inputs

- **images** (`Image`)
- **FPS** (`Float`, default 24.0)
- **audio** (`Audio`, optional)

## Outputs

- **video** (`Video`)

Node type `graft.core@1.0/VideoFromFrames`, category `video`.

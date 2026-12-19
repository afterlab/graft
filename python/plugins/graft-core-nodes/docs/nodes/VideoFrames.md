# Video frames

The frames of a Video value as an image batch, with its frame rate, frame count and audio. A clip without audio gives silence of the clip's length (has audio is then off).

## Inputs

- **video** (`Video`)

## Outputs

- **images** (`Image`)
- **FPS** (`Float`)
- **frame_count** (`Int`)
- **audio** (`Audio`)
- **has_audio** (`Bool`)

Node type `graft.core@1.0/VideoFrames`, category `video`.

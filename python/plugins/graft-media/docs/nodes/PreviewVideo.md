# Preview video

Encode the frames to a temporary mp4 (H.264, or webm VP9 when the build has no libx264) with an optional audio track and a poster frame, so the viewer can play them without saving to the output folder.

## Inputs

- **frames** (`Image`)
- **FPS** (`Float`, default 24.0)
- **audio** (`File<audio/*>`, optional)

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/PreviewVideo`, category `preview`.

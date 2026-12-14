# Save video

Encode the frames to `<prefix>_NNNNN.mp4` or `.webm` in the output folder (ffmpeg: H.264 yuv420p with fast start, or VP9; H.265 and AV1 when the build has them). Quality 0-100 maps to CRF per codec (80 = CRF 25 for H.264, 27 for VP9). Odd sizes are padded to even. An audio track is muxed (AAC in mp4, Opus in webm) and cut to the video length.

## Inputs

- **frames** (`Image`)
- **FPS** (`Float`, default 24.0)
- **audio** (`File<audio/*>`, optional)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **format** (`String`, default mp4)
- **quality** (`Int`, default 80): 100 is visually lossless, 0 the smallest file.
- **codec** (`String`, default auto, advanced)
- **pixel_format** (`String`, default yuv420p, advanced)

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/SaveVideo`, category `video`.

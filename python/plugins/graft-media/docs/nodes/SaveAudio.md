# Save audio

Write audio to `<prefix>_NNNNN.<format>` in the output folder: flac and wav are lossless, mp3 and opus follow the quality (0-100).

## Inputs

- **audio** (`File<audio/*>`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **format** (`String`, default flac)
- **quality** (`Int`, default 80): mp3 and opus only.

## Outputs

- **file** (`File<audio/*>`)

Node type `graft.media@1.0/SaveAudio`, category `audio`.

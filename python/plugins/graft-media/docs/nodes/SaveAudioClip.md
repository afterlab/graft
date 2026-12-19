# Save audio

Encode an Audio value to `<prefix>_NNNNN.<ext>` in the output folder (FLAC and WAV lossless, MP3 and Opus by quality).

## Inputs

- **audio** (`Audio`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default flac)
- **quality** (`Int`, default 80): mp3, opus and vorbis only.
- **title** (`String`, default "", advanced): Written as the title tag.
- **prompt** (`String`, default "", advanced): Written as a prompt tag (the text that made the audio).
- **lyrics** (`String`, default "", advanced): Written as lyrics (a Vorbis LYRICS comment, an ID3 USLT frame).
- **workflow** (`String`, default "", advanced): Written as a workflow tag (for example the graph JSON).

## Outputs

- **file** (`File<audio/*>`)

Node type `graft.media@1.1/SaveAudioClip`, category `audio`.

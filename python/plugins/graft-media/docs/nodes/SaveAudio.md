# Save audio (file)

Write audio to `<prefix>_NNNNN.<format>` in the output folder: flac and wav are lossless, mp3 and opus follow the quality (0-100).

Old workflows still run with this node, but it is hidden from Add Node: use Save audio, which takes the sound itself.

## Inputs

- **audio** (`File<audio/*>`)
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

Node type `graft.media@1.1/SaveAudio`, category `audio`.

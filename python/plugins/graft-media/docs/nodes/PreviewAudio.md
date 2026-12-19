# Preview audio (file)

Show audio in the viewer: wav, flac, mp3 and ogg vorbis are copied to the temp folder as they are, anything else is transcoded to FLAC so the app can decode it.

Old workflows still run with this node, but it is hidden from Add Node: use Preview audio, which takes the sound itself.

## Inputs

- **audio** (`File<audio/*>`)

## Outputs

- **file** (`File<audio/*>`)

Node type `graft.media@1.0/PreviewAudio`, category `preview`.

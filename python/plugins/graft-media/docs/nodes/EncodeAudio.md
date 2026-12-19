# Encode audio

Encode an Audio value to FLAC, WAV, MP3, Opus or Ogg Vorbis in the temp folder, with the prompt, lyrics and workflow written as tags (Vorbis comments, or ID3 in MP3). The file goes on to a node that takes an audio file, such as Remux video.

## Inputs

- **audio** (`Audio`)
- **format** (`String`, default flac)
- **quality** (`Int`, default 80): mp3, opus and vorbis only.
- **title** (`String`, default "", advanced): Written as the title tag.
- **prompt** (`String`, default "", advanced): Written as a prompt tag (the text that made the audio).
- **lyrics** (`String`, default "", advanced): Written as lyrics (a Vorbis LYRICS comment, an ID3 USLT frame).
- **workflow** (`String`, default "", advanced): Written as a workflow tag (for example the graph JSON).

## Outputs

- **file** (`File<audio/*>`)

Node type `graft.media@1.0/EncodeAudio`, category `audio`.

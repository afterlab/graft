# Save subtitles

Write cues to <prefix>_NNNNN.srt or .vtt in the output folder.

## Inputs

- **cues** (`String`): Cues JSON, as from Whisper or Load subtitles (an SRT or WebVTT text works too).
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default srt)

## Outputs

- **file** (`File<text/*>`)

Node type `graft.media@1.0/SaveSubtitles`, category `video/subtitles`.

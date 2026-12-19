# Add soft subtitles

Add the cues to a video file as a selectable subtitle track (soft subtitles). Picture and sound are copied without re-encoding. mp4 stores them as mov_text, mkv as SRT, webm as WebVTT; auto keeps the source's container (mp4/mov -> mp4, webm -> webm, anything else -> mkv). Subtitle tracks the source already has are dropped. Use the burn-in node for subtitles drawn into the picture.

## Inputs

- **video** (`File<video/*>`)
- **cues** (`String`): Cues JSON, as from Whisper or Load subtitles (an SRT or WebVTT text works too).
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **container** (`String`, default auto)
- **language** (`String`, default eng): Three-letter language code of the track (eng, deu, jpn...).
- **title** (`String`, default "", advanced): Track name shown by players.

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/MuxSubtitles`, category `video/subtitles`.

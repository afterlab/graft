# Remux video

Copy a video file into another container (mp4, mov, mkv, webm) without re-encoding the picture: no quality loss and fast. The source sound is copied, dropped, or replaced by an audio file (encoded to AAC, Opus for webm). A start or duration cuts at the keyframe before it. A codec the container cannot hold is refused; use Save video to re-encode.

## Inputs

- **file** (`File<video/*>`)
- **filename_prefix** (`String`, default graft_remux): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default mp4)
- **start** (`Float`, default 0.0): Seconds to skip at the start (cuts at the keyframe before it).
- **duration** (`Float`, default 0.0): Seconds to keep; 0 = to the end.
- **drop_audio** (`Bool`, default false): Leave the sound out.
- **audio** (`File<audio/*>`, optional): Replace the sound with this file.

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/RemuxVideo`, category `video`.

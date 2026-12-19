# Set video timecode

Write a start timecode and a reel name into a copy of a video file without re-encoding (the streams are copied). mp4 and mov get a QuickTime timecode track that editors and EDL tools read (a reel name needs QuickTime, so an mp4 with a reel name is written as .mov); other containers get the tags. An empty field keeps what the file already has. Output: <prefix>_NNNNN.<same extension>.

## Inputs

- **file** (`File<video/*>`)
- **timecode** (`String`, default 01:00:00:00): hh:mm:ss:ff, or hh:mm:ss;ff for drop-frame; empty keeps the file's.
- **reel_name** (`String`, default ""): Tape / reel name (up to 64 characters); empty keeps the file's.
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/SetVideoTimecode`, category `video`.

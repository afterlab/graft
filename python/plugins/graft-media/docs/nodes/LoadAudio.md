# Load audio (file)

Read an audio file, optionally trimmed to a time range. An untrimmed audio file is passed on as it is; a trimmed one (or the sound of a video file) becomes a FLAC in the session temp folder.

Old workflows still run with this node, but it is hidden from Add Node: use Load audio, whose sound every audio node takes (Audio info tells its rate, channels and length).

## Inputs

- **file** (`File<audio/*>`)
- **start** (`Float`, default 0.0): Start in seconds.
- **duration** (`Float`, default 0.0): Length in seconds; 0 = to the end.

## Outputs

- **audio** (`File<audio/*>`)
- **sample_rate** (`Int`)
- **channels** (`Int`)
- **duration** (`Float`)

Node type `graft.media@1.0/LoadAudio`, category `audio`.

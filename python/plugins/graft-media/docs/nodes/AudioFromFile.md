# Audio from file

Read an audio file (or the sound of a video) as lossless audio: an optional time range, a target sample rate and a mono or stereo layout.

## Inputs

- **file** (`File<audio/*>`)
- **start** (`Float`, default 0.0): Start in seconds.
- **duration** (`Float`, default 0.0): Length in seconds; 0 = to the end.
- **Sample rate** (`Int`, default 0): Target rate in Hz; 0 keeps the file's rate.
- **channels** (`String`, default keep)

## Outputs

- **audio** (`Audio`)
- **sample_rate** (`Int`)
- **channels** (`Int`)
- **duration** (`Float`)

Node type `graft.media@1.0/AudioFromFile`, category `audio`.

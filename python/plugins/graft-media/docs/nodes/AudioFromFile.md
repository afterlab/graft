# Audio from file

Load audio for a path that arrives as text or a file: an optional time range, a target sample rate and a mono or stereo layout, with the rate, channels and length as outputs. To pick a file by hand, use Load audio.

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

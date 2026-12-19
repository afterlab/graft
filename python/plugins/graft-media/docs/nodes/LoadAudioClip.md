# Load audio clip

Decode an audio file (or the sound of a video file) into an Audio value: float32 samples [1, channels, samples] in -1..1 at the file's sample rate, or at the rate given. The time range is applied while decoding.

## Inputs

- **file** (`File<audio/*>`)
- **start** (`Float`, default 0.0): Start in seconds.
- **duration** (`Float`, default 0.0): Length in seconds; 0 = to the end.
- **sample_rate** (`Int`, default 0, advanced): Resample to this rate; 0 = the file's rate.

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/LoadAudioClip`, category `audio`.

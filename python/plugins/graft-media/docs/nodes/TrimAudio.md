# Trim audio

Keep the part between start and end (seconds); end 0 = to the end.

## Inputs

- **audio** (`Audio`)
- **start** (`Float`, default 0.0): Start in seconds.
- **end** (`Float`, default 0.0): End in seconds; 0 = to the end.

## Outputs

- **audio** (`Audio`)
- **duration** (`Float`)

Node type `graft.media@1.1/TrimAudio`, category `audio/edit`.

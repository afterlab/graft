# Seconds to latent frames

How many latent frames a model family uses for this many seconds of audio (a family's latent rate is fixed by its autoencoder).

## Inputs

- **arch** (`String`, default ltx2)
- **seconds** (`Float`, default 10.0): Length in seconds.
- **rounding** (`String`, default round)
- **custom_rate** (`Float`, default 0.0, advanced): Frames per second, for arch custom.

## Outputs

- **frames** (`Int`)

Node type `graft.media@1.0/SecondsToLatentFrames`, category `audio/latent`.

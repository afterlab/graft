# Latent frames to seconds

The seconds of audio that a number of latent frames of a model family cover.

## Inputs

- **arch** (`String`, default ltx2)
- **frames** (`Int`, default 250)
- **custom_rate** (`Float`, default 0.0, advanced): Frames per second, for arch custom.

## Outputs

- **seconds** (`Float`)

Node type `graft.media@1.0/LatentFramesToSeconds`, category `audio/latent`.

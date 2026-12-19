# Empty LTX-2.5 latent

A zero audio-video latent for LTX-2.5: video of `frames` (8n+1, rounded down) at width x height (multiples of 32), with audio of the same length (25 audio latents per second). Give the Sampler this latent; Split audio-video latent separates the parts for the two VAE decodes.

## Inputs

- **width** (`Int`, default 768)
- **height** (`Int`, default 512)
- **frames** (`Int`, default 121): Pixel frames (8n+1: 9, 17, ..., 121, ...).
- **fps** (`Float`, default 24.0): The audio lasts frames / fps seconds.
- **batch** (`Int`, default 1)

## Outputs

- **latent** (`Latent<ltx2>`)

Node type `graft.ltx@1.0/EmptyLTXLatent`, category `latent/empty`.

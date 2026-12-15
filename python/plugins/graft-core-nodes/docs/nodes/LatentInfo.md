# Latent info

The size of a latent in pixels, its batch size, channel count and architecture. Video and audio latents also report their frame count and length in seconds, read from the architecture's latent layout (frames and seconds are 0 for a still-image latent; seconds is reported for audio latents, which have a rate).

## Inputs

- **latent** (`Latent<A>`)

## Outputs

- **pixel width** (`Int`)
- **pixel height** (`Int`)
- **batch** (`Int`)
- **frames** (`Int`)
- **seconds** (`Float`)
- **channels** (`Int`)
- **arch** (`String`)

Node type `graft.core@1.0/LatentInfo`, category `latent/info`.

# Empty audio-video latent

A zero latent for a joint audio-video family (video of `frames` at `fps`, with audio of the same length) or for an audio family (`seconds`). The family's latent layout sets the sizes.

## Inputs

- **arch** (`String`, default h3)
- **width** (`Int`, default 768)
- **height** (`Int`, default 512)
- **frames** (`Int`, default 97): Pixel frames (the family's frame rule rounds them).
- **fps** (`Float`, default 24.0): The audio lasts frames / fps seconds.
- **seconds** (`Float`, default 5.0, advanced): Audio families only.
- **batch** (`Int`, default 1)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/EmptyAVLatent`, category `latent/empty`.

# Empty audio latent

A zero audio latent of a model family for this many seconds (the sampler adds the noise). Frames per second and the latent layout come from the family.

## Inputs

- **arch** (`String`, default ltx2)
- **seconds** (`Float`, default 10.0): Length in seconds.
- **batch** (`Int`, default 1)
- **custom_rate** (`Float`, default 0.0, advanced): Frames per second, for arch custom.
- **custom_channels** (`Int`, default 0, advanced): Latent channels, for arch custom.
- **custom_features** (`Int`, default 0, advanced): Features per frame, for arch custom; 0 = a [B, C, L] latent.

## Outputs

- **latent** (`Latent<A>`)
- **frames** (`Int`)

Node type `graft.media@1.1/EmptyAudioLatent`, category `audio/latent`.

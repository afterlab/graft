# Audio latent mask

Mark a time range of an audio latent to be regenerated (1) and keep the rest (0): sets the latent's noise mask from start and end seconds (end 0 = to the end). Needs the latent's frame rate: the sample rate of its family, or the custom rate.

## Inputs

- **latent** (`Latent<A>`)
- **start** (`Float`, default 0.0): Start of the region in seconds.
- **end** (`Float`, default 0.0): End of the region in seconds; 0 = to the end.
- **custom_rate** (`Float`, default 0.0, advanced): Frames per second, when the latent's arch is not a known audio family.

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.media@1.1/AudioLatentMask`, category `audio/latent`.

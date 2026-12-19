# VAE encode audio

Encode audio into a latent with an audio VAE. The audio is resampled to the VAE's sample rate and, where the VAE needs it, made mono or stereo.

## Inputs

- **VAE** (`Vae<A>`)
- **audio** (`Audio`)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.media@1.0/VAEEncodeAudio`, category `audio/latent`.

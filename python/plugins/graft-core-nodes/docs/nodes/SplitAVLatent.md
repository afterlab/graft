# Split audio-video latent

The video part and the audio part of a joint audio-video latent, each with its noise mask (for the VAE decoders, or to edit one part and join them again).

## Inputs

- **latent** (`Latent<A>`)

## Outputs

- **video** (`Latent<A>`)
- **audio** (`Latent<A>`)

Node type `graft.core@1.0/SplitAVLatent`, category `latent/av`.

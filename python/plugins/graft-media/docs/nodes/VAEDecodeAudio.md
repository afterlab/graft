# VAE decode audio

Decode an audio latent into audio with an audio VAE (the family's decoder and vocoder, picked by the VAE).

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/VAEDecodeAudio`, category `audio/latent`.

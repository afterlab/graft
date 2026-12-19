# MiniMax Music 3 decode

Decode MiniMax Music 3 latents to 44.1 kHz stereo audio with the Flow-VAE decoder (in exact tiles, so long songs fit).

## Inputs

- **VAE** (`Vae<minimax_music3>`)
- **latent** (`Latent<minimax_music3>`)

## Outputs

- **audio** (`Audio`)

Node type `graft.music@1.0/MiniMaxMusic3Decode`, category `music/minimax_music3`.

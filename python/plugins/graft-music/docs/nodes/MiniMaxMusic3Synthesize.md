# MiniMax Music 3 synthesize

Turn the frames into Flow-VAE latents by flow matching, in 8 s windows blended into each other; decode them with MiniMax Music 3 decode or VAE decode audio.

## Inputs

- **DiT** (`Model<minimax_music3>`)
- **frames** (`Opaque<graft.music.minimax_music3_frames>`)
- **steps** (`Int`, default 30): Euler steps per window (30 upstream).
- **guidance** (`Float`, default 1.7): Classifier-free guidance against an empty condition (1.7 upstream).
- **seed** (`Int`, default -1, advanced): -1: continue the generate node's random stream (one seed for the whole song, as upstream); else a seed for the noise alone.

## Outputs

- **latent** (`Latent<minimax_music3>`)

Node type `graft.music@1.0/MiniMaxMusic3Synthesize`, category `music/minimax_music3`.

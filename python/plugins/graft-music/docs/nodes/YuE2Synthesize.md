# YuE2 synthesize

Turn semantic tokens into VAE latents (one 64-channel frame per token) by flow matching; decode them with YuE2 decode or VAE decode audio.

## Inputs

- **model** (`Model<yue2>`)
- **tokens** (`Opaque<graft.music.yue2_tokens>`)
- **steps** (`Int`, default 32): Midpoint ODE steps (32 upstream).

## Outputs

- **latent** (`Latent<yue2>`)

Node type `graft.music@1.0/YuE2Synthesize`, category `music/yue2`.

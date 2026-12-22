# Empty SANA-Video latent

A zero joint latent for SANA-Video 2.5: video of width x height (multiples of 32; 1344x768 or 768x1344 as released) for seconds x 24 + 1 frames (8n+1; the decoder drops the last), and 40 audio latents a second (stereo, 64 values). The release makes 5, 10 and 15 s.

## Inputs

- **width** (`Int`, default 1344)
- **height** (`Int`, default 768)
- **seconds** (`Int`, default 5): Clip length: 5, 10 or 15 as released.
- **batch** (`Int`, default 1)

## Outputs

- **latent** (`Latent<sana_video25>`)

Node type `graft.ltx@1.0/EmptySanaVideo25Latent`, category `latent/empty`.

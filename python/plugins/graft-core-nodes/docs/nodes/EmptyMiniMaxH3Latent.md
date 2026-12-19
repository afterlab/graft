# Empty MiniMax H3 latent

The joint latent MiniMax H3 generates: video at 24 fps (frames rounded up to 17n+5, 5n+2 latent frames) and stereo 32 kHz sound of the same length (40 audio latents per second). The release generates 5 to 15 s with a short edge of 768 and at most 768x1344 (1344x768 is its 16:9 canvas); shorter clips run too (unconfirmed quality). 768p x 15 s is about 108k rows in one attention sequence: minutes per step on one card; try 448x256 or 640x384 and 5 s first.

## Inputs

- **width** (`Int`, default 1344)
- **height** (`Int`, default 768)
- **frames** (`Int`, default 124): At 24 fps; rounded up to 17n+5 (124 = 5.2 s).
- **batch** (`Int`, default 1)

## Outputs

- **latent** (`Latent<h3>`)
- **frames** (`Int`)

Node type `graft.core@1.0/EmptyMiniMaxH3Latent`, category `latent/empty`.

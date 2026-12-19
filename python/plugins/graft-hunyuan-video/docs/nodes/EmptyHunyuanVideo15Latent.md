# Empty latent (HunyuanVideo 1.5)

A zero HunyuanVideo 1.5 video latent for text to video: 32 channels at 1/16 of the frame size, (length - 1) / 4 + 1 latent frames (length 4n+1), 24 fps. 480p is 848x480, 720p 1280x720.

## Inputs

- **width** (`Int`, default 848)
- **height** (`Int`, default 480)
- **length** (`Int`, default 49): Frames (4n+1).
- **batch** (`Int`, default 1)

## Outputs

- **latent** (`Latent<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.0/EmptyHunyuanVideo15Latent`, category `latent/empty`.

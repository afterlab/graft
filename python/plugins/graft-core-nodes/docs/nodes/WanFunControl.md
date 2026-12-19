# Wan Fun control

Conditioning for the Wan 2.2 Fun networks (Load Wan Fun model), on both prompts. control_frames: the control frames (depth, pose, canny, lines ... from the preprocessors, one picture per frame) for Fun Control. start_image / end_image: pictures the clip starts / ends on. reference_image: a picture whose look the clip takes (Fun Control). camera: a trajectory from Wan Fun camera (Control-Camera). What the loaded network does not read is ignored. The latent is the clip to sample; frames counts its pictures (4n+1).

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **control_frames** (`Image`, optional): Control frames; fewer than frames: the last one is held.
- **start_image** (`Image`, optional)
- **end_image** (`Image`, optional)
- **reference_image** (`Image`, optional): Fun Control: the look to follow (a zero latent when absent, as upstream).
- **camera** (`String`, optional): Control-Camera: a camera trajectory (Wan Fun camera).
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **frames** (`Int`, default 81): Pixel frames (4n+1).
- **batch** (`Int`, default 1, advanced)

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.1/WanFunControl`, category `conditioning/video`.

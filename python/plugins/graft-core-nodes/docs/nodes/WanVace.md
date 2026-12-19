# Wan VACE

The VACE context for a Wan VACE model (Load Wan VACE model), on both prompts. reference_image: pictures whose subject, character or style the clip takes (every picture of the batch is one reference, up to 4). control_frames: control frames (pose, depth, lines, gray scale, a layout ... one picture per frame) the clip follows. Either, both or neither. The latent is the clip to sample with one latent frame per reference before it: after sampling, Wan VACE trim references drops them. Chain the node to stack contexts.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **control_frames** (`Image`, optional): Control frames, scaled to cover the size and centre-cropped; fewer than frames: the rest is gray (no control).
- **reference_image** (`Image`, optional): Reference pictures (a batch: one reference each).
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **frames** (`Int`, default 81): Pixel frames (4n+1).
- **batch** (`Int`, default 1, advanced)
- **strength** (`Float`, default 1.0): Scale of the VACE hints (the reference's context scale).
- **reference_fit** (`String`, default pad, advanced): pad: the whole picture on white, as the reference does; crop: cover the size and centre-crop.

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.1/WanVace`, category `conditioning/video`.

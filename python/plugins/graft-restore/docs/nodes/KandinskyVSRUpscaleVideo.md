# Kandinsky VSR upscale video

Upscale a video clip x2, x2.25 or x4 with Kandinsky 6.0 VSR 2.0: the frame's latent is cut into overlapping tiles, each enlarged by the latent upscaler, refined by the transformer in two steps, decoded and blended back. Long clips run in windows of frames cross-faded into each other. Frame rate and sound are kept.

## Inputs

- **model** (`Model<kandinsky_vsr>`)
- **Latent upscaler** (`Model<kandinsky_vsr_upscaler>`)
- **VAE** (`Model<kandinsky_vsr_vae>`)
- **video** (`Video`)
- **scale** (`String`, default x2): x2.25 enlarges the frames 1.125x (bilinear) before the x2 model, as the release does.
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **tile** (`String`, default auto, advanced): Output size (width x height) of the tiles the transformer refines; auto: the trained one closest to the frame's shape.
- **overlap** (`Float`, default 0.2, advanced): Least share of a tile that overlaps its neighbour, blended with a Hann window (the release's 0.2).
- **window** (`Int`, default 121, advanced): Frames per window (the release ran 121, 5 s at 24 fps); a longer clip runs window by window.
- **Window overlap** (`Int`, default 8, advanced): Frames two windows share, cross-faded.

## Outputs

- **video** (`Video`)

Node type `graft.restore@1.0/KandinskyVSRUpscaleVideo`, category `restore/kandinsky-vsr`.

# Upscale latent

Resize a latent by a factor or to a pixel size (the hires-fix building block). The noise mask is resized with it. A joint audio-video latent keeps its sound.

## Inputs

- **latent** (`Latent<A>`)
- **method** (`String`, default bicubic): bilinear and bislerp soften fine detail more than bicubic: with SDXL give the second pass a denoise of 0.6 or more after them, or it can leave horizontal streaks in textures (bicubic is clean at 0.5).
- **mode** (`String`, default by_factor)
- **factor** (`Float`, default 1.5)
- **width** (`Int`, default 1536)
- **height** (`Int`, default 1536)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/LatentUpscale`, category `latent/upscale`.

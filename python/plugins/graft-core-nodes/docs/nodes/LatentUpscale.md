# Upscale latent

Resize a latent by a factor or to a pixel size (the hires-fix building block). The noise mask is resized with it.

## Inputs

- **latent** (`Latent<A>`)
- **method** (`String`, default bicubic)
- **mode** (`String`, default by_factor)
- **factor** (`Float`, default 1.5)
- **width** (`Int`, default 1536)
- **height** (`Int`, default 1536)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/LatentUpscale`, category `latent/upscale`.

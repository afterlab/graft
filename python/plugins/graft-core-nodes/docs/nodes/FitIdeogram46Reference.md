# Fit Ideogram 4.6 reference

Size a reference picture as the release does (at most 4096 x 4096 pixels, sides down to multiples of 32, bicubic) and give the output latent its size, or width x height when they are set. Encode the picture with VAE encode and add it with Reference latent; the first reference sets the output size. Sides of 256 to 8192 pixels and an aspect ratio of at most 6:1.

## Inputs

- **image** (`Image`)
- **width** (`Int`, default 0): Output width (0: the reference's).
- **height** (`Int`, default 0): Output height (0: the reference's).

## Outputs

- **image** (`Image`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.0/FitIdeogram46Reference`, category `conditioning/image`.

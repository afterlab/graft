# VAE encode

Encode an image into a latent (the distribution mean, so it is deterministic). Sides are cropped to the VAE's multiple. A decoder-only VAE is a compile-time error (vae.no_encoder).

## Inputs

- **VAE** (`Vae<A>`)
- **image** (`Image`)
- **tiled** (`Bool`, default false): Encode in overlapping tiles to bound memory.
- **tile_size** (`Int`, default 512, advanced): Tile side in pixels.

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/VAEEncode`, category `latent/vae`.

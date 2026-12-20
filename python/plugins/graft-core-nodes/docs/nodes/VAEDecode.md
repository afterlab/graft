# VAE decode

Decode a latent into an image. Tiled decoding bounds memory for large images (diffusers' tiled VAE).

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)
- **tiled** (`Bool`, default false)
- **tile_size** (`Int`, default 512, advanced): Tile side in pixels.
- **overlap** (`Int`, default 64, advanced): Tile overlap in pixels.
- **crop_to** (`String`, default "", advanced): WxH: crop the picture (centred) to this size. Leave it empty: a size the family cannot sample directly is cropped back by itself.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.1/VAEDecode`, category `latent/vae`.

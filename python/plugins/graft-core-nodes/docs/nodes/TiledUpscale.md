# Tiled upscale

Upscale an image and re-render it tile by tile at a low denoise (Ultimate-SD-Upscale style): each tile with its context goes through VAE encode, the sampler and VAE decode and is pasted back with a feathered mask. Seam fix modes re-render the tile boundaries afterwards: band (a strip along each seam), half_tile (tiles centred on the seams), half_tile_intersections (plus tiles on the crossings). Tile k uses seed + k.

## Inputs

- **image** (`Image`)
- **model** (`Model<A>`)
- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional)
- **VAE** (`Vae<A>`)
- **upscale_model** (`Opaque<graft.core.upscale_model>`, optional): Upscales first (then Lanczos to the exact size); without it the image is scaled with Lanczos.
- **upscale_by** (`Float`, default 2.0)
- **tile_width** (`Int`, default 1024)
- **tile_height** (`Int`, default 1024)
- **tile_padding** (`Int`, default 32): Context rendered around every tile.
- **mask_blur** (`Int`, default 8): Feather width of the paste (capped at the padding).
- **seam_fix** (`String`, default none)
- **seam_fix_denoise** (`Float`, default 0.35)
- **seam_fix_width** (`Int`, default 64): Strip width of the band mode.
- **seam_fix_padding** (`Int`, default 32)
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **steps** (`Int`, default 20)
- **CFG** (`Float`, default 6.0): Classifier-free guidance scale, the same for every model: 1 runs one pass and does not read the negative prompt.
- **sampler** (`String`, default dpmpp_2m)
- **scheduler** (`String`, default karras)
- **denoise** (`Float`, default 0.35)
- **tiled_decode** (`Bool`, default false, advanced): Decode each tile with the VAE's own tiling (less memory).

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/TiledUpscale`, category `image/upscale`.

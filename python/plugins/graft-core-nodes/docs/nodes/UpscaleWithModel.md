# Upscale with model

Upscale an image with an upscaling model, in overlapping tiles blended across the overlap. A tile_size of 0 runs the whole image at once; an out-of-memory error halves the tile and retries.

## Inputs

- **upscale_model** (`Opaque<graft.core.upscale_model>`)
- **image** (`Image`)
- **tile_size** (`Int`, default 512): Tile side in input pixels; 0 = no tiling.
- **overlap** (`Int`, default 32): Overlap between tiles, in input pixels.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.1/UpscaleWithModel`, category `image/upscale`.

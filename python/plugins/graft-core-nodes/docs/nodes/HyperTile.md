# HyperTile (SD 1.x, SDXL)

Run the self-attention of an SD UNet (SD 1.5, SDXL) on tiles of about tile_size pixels at the top UNet levels: much faster at large sizes, with the local detail kept. SDXL's first level has no attention, so it needs max_depth 1 or more. A tile size as large as the picture leaves the model unchanged.

## Inputs

- **model** (`Model<A>`)
- **tile_size** (`Int`, default 256): Smallest tile side in pixels.
- **swap_size** (`Int`, default 2, advanced): How many of the smallest tile layouts each call picks from at random (seeded).
- **max_depth** (`Int`, default 1): Deepest UNet level tiled (0: the full-size level only).
- **scale_depth** (`Bool`, default false, advanced): Halve the tile side per level, so deeper levels get as many tiles as the top one.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced): Which tile layouts are drawn.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/HyperTile`, category `sampling/resolution`.

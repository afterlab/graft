# TRELLIS.2 upsample structure

The first step of the release's 1024 / 1536 cascade: the shape decoder grows the cells of a 512 shape latent and they are pooled to the grid of the target resolution (64 for 1024, 96 for 1536). Sample the shape latent again on them with the 1024 shape flow and 1024 conditioning. For 1536, the resolution steps down by 128 while the cells exceed max_tokens (never below 1024).

## Inputs

- **decoder** (`Model<trellis2>`): The shape decoder checkpoint.
- **latent** (`Opaque<graft.mesh3d.trellis2_latent>`): The 512 shape latent.
- **resolution** (`Int`, default 1024): 1024 or 1536.
- **max_tokens** (`Int`, default 49152, advanced): Largest cell count to sample at the target resolution (the release's default).

## Outputs

- **voxels** (`Opaque<graft.mesh3d.voxels>`)
- **resolution** (`Int`)
- **count** (`Int`)

Node type `graft.mesh3d@1.0/Trellis2UpsampleStructure`, category `3d/trellis2`.

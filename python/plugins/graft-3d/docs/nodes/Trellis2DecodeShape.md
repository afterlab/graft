# TRELLIS.2 decode shape

Decode a shape latent with the shape decoder (SC-VAE) into an O-Voxel on a grid 16 times finer (512 or 1024): which cells the surface passes through, a dual vertex per cell and the quads joining them. The mesh output is that surface, untextured and not yet cleaned (no hole filling or simplification). The O-Voxel feeds the texture decoder.

## Inputs

- **decoder** (`Model<trellis2>`): The shape decoder checkpoint (shape_dec_next_dc_f16c32).
- **latent** (`Opaque<graft.mesh3d.trellis2_latent>`): A shape latent.

## Outputs

- **ovoxel** (`Opaque<graft.mesh3d.ovoxel>`)
- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **vertices** (`Int`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/Trellis2DecodeShape`, category `3d/trellis2`.

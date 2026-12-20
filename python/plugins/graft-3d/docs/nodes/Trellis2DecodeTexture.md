# TRELLIS.2 decode texture

Decode a texture latent with the texture decoder (SC-VAE) into PBR attributes (base colour, metallic, roughness, alpha) on the cells of the shape's O-Voxel; the decoder follows the shape decoder's subdivisions, so the texture latent must come from this shape latent. The mesh output is the shape's surface with the base colour and alpha as vertex colours and metallic / roughness as vertex attributes.

## Inputs

- **decoder** (`Model<trellis2>`): The texture decoder checkpoint (tex_dec_next_dc_f16c32).
- **latent** (`Opaque<graft.mesh3d.trellis2_latent>`): A texture latent.
- **shape** (`Opaque<graft.mesh3d.ovoxel>`): The O-Voxel of TRELLIS.2 decode shape for the same object.

## Outputs

- **ovoxel** (`Opaque<graft.mesh3d.ovoxel>`)
- **mesh** (`Opaque<graft.mesh3d.mesh>`)

Node type `graft.mesh3d@1.0/Trellis2DecodeTexture`, category `3d/trellis2`.

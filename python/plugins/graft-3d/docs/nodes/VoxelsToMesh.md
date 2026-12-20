# Voxels to mesh

The blocky surface of a voxel set: one quad per exposed cell face, flat normals, cell colours when the voxels carry them. Useful to look at a sparse structure before decoding a full mesh.

## Inputs

- **voxels** (`Opaque<graft.mesh3d.voxels>`)

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/VoxelsToMesh`, category `3d/mesh`.

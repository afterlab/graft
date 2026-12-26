# Load splat

Read 3D Gaussians from a standard 3DGS binary PLY (the INRIA layout) or an SPZ file. A PLY is read in OpenCV axes (as 3DGS training writes them) unless Graft's own comment in it says otherwise; an SPZ is read in OpenGL axes, as the format stores them. A mesh or point-cloud PLY, or a damaged file, is refused with the reason.

## Inputs

- **file** (`File<model/x-gaussian-splat>`)

## Outputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **count** (`Int`)

Node type `graft.mesh3d@1.0/LoadSplat`, category `3d/splat`.

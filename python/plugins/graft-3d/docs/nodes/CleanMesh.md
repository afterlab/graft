# Clean up mesh

Repair and lighten a generated mesh: drop degenerate and duplicate faces, take sheets that share an edge with more than two faces apart, wind every face the same way and outwards, close small holes, remove small floating parts, and simplify to a face budget (quadric error edge collapses). Vertex colours and attributes follow the surface; normals are recomputed. Clean a mesh before it is UV-mapped and textured: one with UVs or textures is refused.

## Inputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **Target faces** (`Int`, default 200000): Simplify to at most this many triangles; 0 = no simplification.
- **Fill holes up to** (`Float`, default 0.02): Largest hole perimeter that is closed, as a share of the bounding-box diagonal; 0 = off.
- **Smallest part** (`Float`, default 1e-05, advanced): Floating parts with a smaller area are removed, as a share of the squared bounding-box diagonal; 0 = keep all.
- **fix_winding** (`Bool`, default true, advanced): Wind every face consistently and outwards (hole filling needs it).

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **vertices** (`Int`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/CleanMesh`, category `3d/mesh`.

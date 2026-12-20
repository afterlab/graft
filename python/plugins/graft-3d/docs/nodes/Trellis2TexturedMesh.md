# TRELLIS.2 textured mesh

The release's GLB export of an O-Voxel: the dual-grid surface is cleaned (degenerate and duplicate faces, floating parts), taken apart where more than two faces share an edge, wound consistently and outwards, small holes are filled, and it is simplified to the target face count; then it is UV-unwrapped into one atlas (xatlas; surfaces of many loose sheets, such as fur, by box projection) and the O-Voxel's PBR attributes are baked into a base colour + alpha texture and a metallic-roughness texture. Save it with Save mesh (GLB). Without PBR attributes (the O-Voxel of decode shape) the cleaned, simplified surface comes out untextured.

## Inputs

- **ovoxel** (`Opaque<graft.mesh3d.ovoxel>`): The O-Voxel of TRELLIS.2 decode texture (or decode shape, for geometry only).
- **Target faces** (`Int`, default 500000): Simplify to at most this many triangles (the release's app default is 500,000). UV unwrapping runs on the CPU and takes longer the more faces are kept.
- **texture_size** (`Int`, default 2048): Width and height of both textures, in texels.
- **Fill holes up to** (`Float`, default 0.03, advanced): Largest hole perimeter that is closed, in object units (the object spans a unit cube); 0 = off.
- **Smallest part** (`Float`, default 1e-05, advanced): Floating parts with a smaller surface area are removed (object units squared); 0 = keep all.
- **double_sided** (`Bool`, default true, advanced): Mark the material double-sided, as the release does.

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **vertices** (`Int`)
- **faces** (`Int`)

Node type `graft.mesh3d@1.0/Trellis2TexturedMesh`, category `3d/trellis2`.

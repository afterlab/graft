# Save mesh

Write a mesh to `<prefix>_NNNNN.glb` (glTF binary with embedded PNG textures and a PBR material) or `.obj` (with a .mtl and one PNG per texture) in the output folder. With `poster`, a PNG preview of the mesh is written beside it. A z-up mesh (TRELLIS) is turned to y-up, as glTF expects.

## Inputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default glb)
- **poster** (`Bool`, default true): Also write `<file>.png`, a 512 px preview from the front-right.

## Outputs

- **file** (`File<model/*>`)

Node type `graft.mesh3d@1.0/SaveMesh`, category `3d/mesh`.

# Save splat

Write the Gaussians to `<prefix>_NNNNN.ply` (the standard 3DGS binary PLY that splat viewers and editors read) or `.spz` (Niantic's compressed format, about a tenth of the size, in OpenGL axes) in the output folder. With `poster`, a PNG preview is written beside it.

## Inputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default ply)
- **poster** (`Bool`, default true): Also write `<file>.png`, a 512 px preview from the front.

## Outputs

- **file** (`File<model/x-gaussian-splat>`)

Node type `graft.mesh3d@1.0/SaveSplat`, category `3d/splat`.

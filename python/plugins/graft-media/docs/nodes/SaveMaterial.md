# Save material

Write a material to a folder `<prefix>_NNNNN` in the output folder: `_basecolor.png`, `_normal.png`, `_height.png` (16-bit), `_roughness.png`, `_ao.png`, `_metallic.png` when it has one, and `material.json` naming them and their conventions.

## Inputs

- **material** (`Opaque<graft.media.material>`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.

## Outputs

- **file** (`File<application/vnd.graft.material+json>`)

Node type `graft.media@1.0/SaveMaterial`, category `image/io`.

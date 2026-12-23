# Save Sand3D model

Write what Run Sand3D program made to the output folder under one name: `<prefix>_NNNNN.glb`, the OpenUSD layer beside it as `.usda` and, when it is connected, the program as `.py`, so the model can be edited and run again.

## Inputs

- **glb** (`File<model/gltf-binary>`)
- **usd** (`File<model/vnd.usda>`, optional)
- **program** (`String`, optional): The program the files come from, saved beside them.
- **filename_prefix** (`String`, default sand3d): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder. A relative folder is inside it, and a missing one is made.

## Outputs

- **file** (`File<model/gltf-binary>`)

Node type `graft.sand3d@1.0/SaveSand3DModel`, category `3d/sand3d`.

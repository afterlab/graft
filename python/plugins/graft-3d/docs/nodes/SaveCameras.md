# Save cameras

Write cameras (Solve cameras, Train splat's refined cameras) to `<prefix>_NNNNN.cameras.safetensors` in the output folder: every frame's pose and intrinsics, the frame size, the videos they came from and the solved frames, so that a later workflow can render and fine-tune the splat they belong to (Load cameras). A solve's depth and seed points are not kept.

## Inputs

- **cameras** (`Opaque<graft.core.cameras>`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.

## Outputs

- **file** (`File<application/vnd.graft.cameras+safetensors>`)

Node type `graft.mesh3d@1.0/SaveCameras`, category `3d/splat`.

# Load Pixal3D model

Read one Pixal3D stage: the sparse-structure flow, the shape flow (512 or 1024) or the texture flow (1024). A repackaged file holds all four stages; choose one. Multi-view checkpoints load the same way. `auto` computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.

## Inputs

- **file** (`ModelFile<mesh_model>`)
- **stage** (`String`, default auto): auto for a one-stage file; for the all-stages file the stage to read.
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<pixal3d>`)
- **stage** (`String`)

Node type `graft.mesh3d@1.0/LoadPixal3DModel`, category `loaders/3d`.

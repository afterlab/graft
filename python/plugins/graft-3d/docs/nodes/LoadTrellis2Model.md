# Load TRELLIS.2 model

Read one TRELLIS.2 checkpoint: the sparse-structure flow or its decoder, a shape or texture flow (512 or 1024), or the shape or texture decoder (SC-VAE). The stage and network size come from the file. `auto` keeps the release's compute precision (bf16 flows, fp16 decoders) on a GPU and uses fp32 on a CPU-only machine.

## Inputs

- **file** (`ModelFile<mesh_model>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<trellis2>`)
- **stage** (`String`)

Node type `graft.mesh3d@1.0/LoadTrellis2Model`, category `loaders/3d`.

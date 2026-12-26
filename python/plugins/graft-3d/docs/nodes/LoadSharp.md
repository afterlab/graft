# Load Apple Sharp

Read Apple Sharp from the release's checkpoint (sharp_2572gikvuh.pt, 2.8 GB). The file is a PyTorch pickle and is opened only with the weights-only reader: tensors alone, no code runs; anything else, or another model's file, is refused with the reason. Sharp computes in fp32, as the release does. The weights are under Apple's Machine Learning Research Model licence: research only, not for commercial use.

## Inputs

- **file** (`ModelFile<mesh_model>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<sharp>`)

Node type `graft.mesh3d@1.0/LoadSharp`, category `loaders/3d`.

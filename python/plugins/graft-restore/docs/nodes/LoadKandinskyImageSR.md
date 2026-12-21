# Load Kandinsky ImageSR

Read a Kandinsky ImageSR bundle folder (model_index.json and transformer/): 2.0 (4B) or 2.0 Flash (2B), told apart by the transformer's tensors. auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.

## Inputs

- **Model folder** (`ModelDir<diffusion_model>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<kandinsky_imagesr>`)

Node type `graft.restore@1.0/LoadKandinskyImageSR`, category `loaders/restore`.

# Load FLUX 3 model

Load a FLUX 3 Image Klein transformer from a single file (bf16 safetensors or GGUF, kept in the file's format). The distilled file (a flow map) samples in 16 Euler steps at CFG 1; the base file in 50 steps at CFG 3.5 with a negative prompt. Use the simple scheduler: on a full schedule it is exactly the release's.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.flux2@1.0/LoadFlux3Model`, category `loaders/diffusion-model`.

# Load FLUX.2 model

Load a FLUX.2 transformer (klein 4B / 9B, distilled or base, or dev) from a single file: bf16 / fp8 safetensors or GGUF, kept in the file's format. The size is read from the file. Distilled klein samples in 4 steps at CFG 1, the base files in about 50 steps at CFG 4 with a negative prompt; dev takes the Mistral text encoder (Load FLUX.2 text encoder), a guidance value (FLUX.2 guidance) and about 50 steps.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.flux2@1.0/LoadFlux2Model`, category `loaders/diffusion-model`.

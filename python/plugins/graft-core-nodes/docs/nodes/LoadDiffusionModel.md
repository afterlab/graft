# Load diffusion model

Load a FLUX.1 dev, schnell, Krea dev or Kontext dev transformer from a single file (bf16 / fp8 safetensors or GGUF). weight_dtype re-stores plain weights, quantize nf4 stores the block linears as 4-bit NF4, memory_mode overrides the worker's mode for this model.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16.
- **quantize** (`String`, default none, advanced): nf4: bitsandbytes 4-bit weights for the double and single blocks (about 6.5 GB resident; needs CUDA).
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadDiffusionModel`, category `loaders/diffusion-model`.

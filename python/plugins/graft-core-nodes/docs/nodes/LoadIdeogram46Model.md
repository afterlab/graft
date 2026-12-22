# Load Ideogram 4.6 model

Load the Ideogram 4.6 dev transformer from its single file: the int8 ConvRot file stays int8, the bf16 file bf16 (or fp8 by weight_dtype). variant sets the Sampler: dev 12 steps, 2step / 3step for the step LoRAs (the same schedule at 2 or 3 steps). Use with Load text encoder (a Qwen3-VL-8B file, family ideogram46) and Load VAE (the FLUX.2 VAE, family ideogram46). Ideogram 4.6 dev is under the Ideogram 4.6 Non-Commercial License: free to use below 1 million USD yearly revenue; above it you need a licence from Ideogram.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default dev): dev: 12 steps. 2step / 3step: the step LoRAs' counts (load the LoRA with Load LoRA).
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; int8 files stay int8). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadIdeogram46Model`, category `loaders/diffusion-model`.

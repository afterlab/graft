# Load Z-Image model

Load a Z-Image Turbo or Base diffusion model from a single file (bf16, fp8, int8 / ConvRot, nvfp4 safetensors or GGUF), kept in its storage format. variant auto reads the file name (base -> Base, else Turbo): Turbo samples in about 9 steps with CFG 1 (one pass), Base in 28-50 steps with CFG 4-6. Use LoadTextEncoder (family zimage, Qwen3-4B) and LoadVAE (family zimage, the FLUX.1 autoencoder) with it.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto): Turbo and Base files have the same shapes; auto takes the variant from the file name.
- **weight_dtype** (`String`, default auto, advanced): Storage of plain linear weights (auto: as the file; quantised and GGUF files stay as they are). Compute is bf16.
- **cfg_normalization** (`Float`, default 0.0, advanced): Base: cap the guided prediction's norm at this times the conditional one's (0 = off; the reference pipeline's cfg_normalization).
- **cfg_truncation** (`Float`, default 1.0, advanced): Base: stop CFG (one pass per step) once the denoising progress 1 - sigma exceeds this (1 = never).
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@2.0/LoadZImageModel`, category `loaders/diffusion-model`.

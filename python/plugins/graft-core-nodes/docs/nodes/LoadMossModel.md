# Load MOSS-Image model

Load a MOSS-Image diffusion model (Base, SFT or a fine-tune such as Kromoss; bf16, fp8 or int8 / ConvRot safetensors), kept in its storage format. Pair it with Load text encoder (family moss, Qwen3.5-9B) and Load VAE (family moss, the FLUX.2 VAE). Defaults: Euler, 50 steps, CFG 3, sigma shift 5, the negative side skipping block 22; a DMD speed LoRA samples in 8 steps at CFG 1.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **uncond_skip_layer** (`Int`, default 22, advanced): The block (0-based) the unconditional (negative) side of CFG skips, as the release does (22); -1 turns skipping off (plain CFG).
- **weight_dtype** (`String`, default auto, advanced): Storage of plain linear weights (auto: as the file; int8 / ConvRot files stay quantised). Compute is bf16 on a GPU, float32 on a CPU-only worker.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadMossModel`, category `loaders/diffusion-model`.

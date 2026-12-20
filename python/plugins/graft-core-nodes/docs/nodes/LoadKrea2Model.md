# Load Krea 2 model

Load a Krea 2 transformer (Turbo or Raw) from a single file: bf16, scaled fp8, int8 / ConvRot int8 and the other quantised formats stay as stored. variant picks the schedule (Raw: the resolution-aware shift, 52 steps with CFG 4.5 in the templates; Turbo: a fixed shift, 8 steps at CFG 1, one pass each); auto reads it from the file name. Use with Load text encoder (a Qwen3-VL-4B file) and Load VAE (the Qwen-Image VAE, family krea2).

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto): auto: turbo when the file name says so, else raw. Pick turbo for a Raw file with the Turbo LoRA.
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@2.0/LoadKrea2Model`, category `loaders/diffusion-model`.

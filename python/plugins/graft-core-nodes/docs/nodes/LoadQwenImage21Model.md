# Load Qwen-Image 2.1 model

Load a Qwen-Image 2.1 transformer (base or Turbo) from a single file: bf16, fp8, int8 / ConvRot int8 and the other quantised formats stay as stored, GGUF stays GGUF. variant picks the schedule (base: 40 steps with the release's shift; Turbo: its 8 saved sigmas); auto reads it from the file name. Use with Load text encoder (a Qwen3-VL-8B file) and Load VAE (the Qwen-Image 2.1 VAE).

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto): The schedule. auto: turbo when the file name says so, else base. Pick turbo for a base file with the Turbo LoRA, 8step / 5step for a base file with the matching step LoRA (its own sigmas, no shift, CFG 1).
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised and GGUF files stay as stored). Compute is bf16.
- **kv_cache** (`Bool`, default true, advanced): Keep the text keys and values of the first step for the later ones (same image, less work per step).
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadQwenImage21Model`, category `loaders/diffusion-model`.

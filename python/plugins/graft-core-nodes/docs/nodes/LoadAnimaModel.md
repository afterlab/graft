# Load Anima model

Load an Anima diffusion model (base, aesthetic, turbo or a Civitai merge; bf16 or fp8 safetensors): the Cosmos-Predict2 2B DiT with its LLM adapter. Pair it with Load text encoder (family anima, Qwen3 0.6B) and the Qwen-Image VAE through Qwen-Image VAE for Anima. Turbo files sample at CFG 1 with 8-12 steps.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file). Compute is bf16 on a GPU, float32 on a CPU-only worker.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<anima>`)

Node type `graft.core@1.0/LoadAnimaModel`, category `loaders/diffusion-model`.

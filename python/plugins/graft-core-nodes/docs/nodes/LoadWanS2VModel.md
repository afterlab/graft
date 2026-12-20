# Load Wan S2V model

Load the Wan 2.2 S2V 14B speech-to-video DiT from a single file (bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored). Its defaults: shift 3, 40 steps, CFG 4.5, 16 fps.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/LoadWanS2VModel`, category `loaders/diffusion-model`.

# Load Wan HuMo model

Load a HuMo video DiT (text + reference pictures + audio to human video) from a single file: HuMo 17B (the Wan 2.1 14B layout with the conditioning channels) or HuMo 1.7B (the 1.3B layout), each with its audio projection and per-block audio cross-attention; bf16, fp16, fp8, scaled fp8, the other quantised formats and GGUF stay as stored. Wire it to the Sampler with the conditioning of Wan HuMo to video.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadWanHuMoModel`, category `loaders/diffusion-model`.

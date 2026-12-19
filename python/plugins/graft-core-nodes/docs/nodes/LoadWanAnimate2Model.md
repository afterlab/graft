# Load Wan Animate-2 model

Load the Wan 2.2 Animate-2 14B DiT from a single file (blocks.N.block.* names). Animate-2 copies the motion of a driving clip in context (no pose or face videos). Its defaults: shift 5, 40 steps, CFG 3, 81-frame segments at 24 fps. Its reference keys and values are large (about 27 GB in bf16 for 81 frames at 832x480): kv_cache_device cpu keeps them in RAM.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **kv_cache_device** (`String`, default gpu, advanced): Where the reference pass's keys and values are kept.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/LoadWanAnimate2Model`, category `loaders/diffusion-model`.

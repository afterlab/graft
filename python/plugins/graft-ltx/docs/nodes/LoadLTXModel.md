# Load LTX-2.5 model

Load an LTX-2.5 audio-video transformer (22B, distilled or dev) from a single file: GGUF, fp8 or bf16 safetensors, kept in the file's format. The text connectors in the file run with it. The distilled file samples 8 steps at CFG 1 on its saved schedule; dev about 30 steps at CFG 3 with LTX guidance and a negative prompt. variant auto reads 'distilled' in the file name.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **variant** (`String`, default auto): distilled: the 8 saved sigmas; dev: the token-count shift (sampling defaults only, same network).
- **weight_dtype** (`String`, default auto, advanced): Storage of the linear weights (auto: as the file; GGUF files stay quantised). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.ltx@1.0/LoadLTXModel`, category `loaders/diffusion-model`.

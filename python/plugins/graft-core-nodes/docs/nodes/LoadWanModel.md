# Load Wan model

Load a Wan 2.1 or Wan 2.2 video DiT from a single file (bf16, fp16, scaled fp8, the other quantised formats and GGUF stay as stored): T2V 1.3B / 14B, I2V 14B, FLF2V 14B, the Wan 2.2 A14B high- and low-noise experts (T2V and I2V) and TI2V 5B. The variant and its schedule (sigma shift, steps, guidance) come from the file's shapes; expert tells Wan 2.1 14B from a Wan 2.2 A14B expert when the file name does not. Wire the high-noise expert to the Sampler's model and the low-noise one to model_2. A 14B model larger than the card streams block by block; a VRAM budget keeps that much of it on the card and streams the rest.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **expert** (`String`, default auto): auto: read from the file name (high_noise / low_noise); wan2.1 for a Wan 2.1 14B file.
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file; quantised files stay as stored). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced): auto follows the worker's memory mode; the others pin this model to gpu, model_offload or sequential_offload.
- **VRAM budget (GB)** (`Float`, default 0.0, advanced): 0: no cap. Otherwise the GB of this model kept on the card; the rest streams block by block (partial residency).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.2/LoadWanModel`, category `loaders/diffusion-model`.

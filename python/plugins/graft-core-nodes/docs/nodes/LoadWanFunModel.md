# Load Wan Fun model

Load a Wan 2.2 Fun network from a single file: Fun Control (a control video such as depth, pose, canny or lines, plus an optional reference picture) or Fun Control-Camera (a camera trajectory), for 5B (Wan 2.2 VAE) or A14B (Wan 2.1 VAE, a high-noise and a low-noise expert: wire the high-noise one to the Sampler's model and the low-noise one to model_2). Quantised files and GGUF stay as stored. Condition it with Wan Fun control.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **expert** (`String`, default auto): A14B only: auto reads high_noise / low_noise from the file name (high when it says neither).
- **weight_dtype** (`String`, default auto, advanced): Storage of the plain linear weights (auto: as the file). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoadWanFunModel`, category `loaders/diffusion-model`.

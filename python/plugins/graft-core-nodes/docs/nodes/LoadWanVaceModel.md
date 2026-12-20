# Load Wan VACE model

Load a Wan VACE file: Wan 2.1 VACE 1.3B or 14B, or a Wan 2.2 VACE Fun A14B expert (wire the high-noise one to the Sampler's model and the low-noise one to model_2). The Wan network and its VACE branch come from the same file. Quantised files and GGUF stay as stored. Condition it with Wan VACE (reference pictures, a control video).

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **expert** (`String`, default auto): auto: a Wan 2.2 A14B expert when the file name says high_noise / low_noise (or Wan 2.2), else Wan 2.1.
- **weight_dtype** (`String`, default auto, advanced): Storage of the network's plain linear weights (auto: as the file). Compute is bf16.
- **memory_mode** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/LoadWanVaceModel`, category `loaders/diffusion-model`.

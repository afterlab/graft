# Load SeedVR2 model

Read a SeedVR2 transformer (3B, 7B or 7B sharp) from a single-file checkpoint that carries the release's text embeddings. fp8, int8 and fp4 files keep their storage; auto computes in bf16 on a GPU and fp32 on a CPU-only machine.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<seedvr2>`)

Node type `graft.restore@1.0/LoadSeedVR2Model`, category `loaders/restore`.

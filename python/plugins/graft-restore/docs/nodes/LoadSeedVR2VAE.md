# Load SeedVR2 VAE

Read the SeedVR2 causal video VAE (8x spatial, 4x temporal, 16 channels). auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.

## Inputs

- **file** (`ModelFile<vae>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **vae** (`Model<seedvr2_vae>`)

Node type `graft.restore@1.0/LoadSeedVR2VAE`, category `loaders/restore`.

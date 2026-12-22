# Load ObsSplat model

Read the ObsSplat file (obssplat.safetensors: format obssplat v1, the model's configuration in its metadata). The weights are float32; on a GPU the encoder, heads, fusion and decoder compute in bf16 and the geometry and the splat in strict float32, as the release does.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<obssplat>`)

Node type `graft.restore@1.0/LoadObsSplatModel`, category `loaders/restore`.

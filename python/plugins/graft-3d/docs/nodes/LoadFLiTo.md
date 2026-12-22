# Load Apple FLiTo

Read Apple FLiTo from its diffusers folder (flito_1step_diffusers, 5.5 GB of safetensors: the DINOv2 encoder, the image adapter, the transformer and LiTo's decoders); every part is checked against its config. Apple's own release is Lightning checkpoints (.ckpt pickles) and is refused with the reason. auto computes in bf16 on a GPU, as the published examples were made, and in fp32 on the CPU. The weights are under Apple's Machine Learning Research Model licence: research only, not for commercial use.

## Inputs

- **folder** (`ModelDir<mesh_model>`)
- **dtype** (`String`, default auto, advanced): auto: bf16 on a GPU, fp32 on the CPU.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<flito>`)

Node type `graft.mesh3d@1.0/LoadFLiTo`, category `loaders/3d`.

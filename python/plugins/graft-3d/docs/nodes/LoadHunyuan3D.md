# Load Hunyuan3D 2.1

Read a Hunyuan3D 2.1 shape model file: the flow-matching DiT, the ShapeVAE and the DINOv2 image encoder are all in it (single-file safetensors, or the release's .ckpt read weights-only). auto computes in fp16 on a GPU and fp32 on a CPU-only machine. The weights carry the Tencent Hunyuan community licence.

## Inputs

- **file** (`ModelFile<mesh_model>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<hunyuan3d>`)
- **vae** (`Model<hunyuan3d_vae>`)
- **encoder** (`Model<dinov2>`)

Node type `graft.mesh3d@1.0/LoadHunyuan3D`, category `loaders/3d`.

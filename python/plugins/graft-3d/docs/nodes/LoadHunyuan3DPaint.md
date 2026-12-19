# Load Hunyuan3D 2.1 paint

Read the Hunyuan3D 2.1 paint folder (hunyuan3d-paintpbr-v2-1: the multi-view PBR UNet with its reference UNet, and the VAE; its text and image encoder folders are not used) and the DINOv2 ViT-g/14 folder the paint model reads the image prompt with. auto computes in fp16 on a GPU and fp32 on a CPU-only machine. The paint weights carry the Tencent Hunyuan community licence.

## Inputs

- **folder** (`ModelDir<mesh_model>`)
- **dino** (`ModelDir<image_encoder>`): facebook/dinov2-giant.
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **paint** (`Model<hunyuan3d_paint>`)
- **vae** (`Model<hunyuan3d_paint_vae>`)
- **encoder** (`Model<dinov2>`)

Node type `graft.mesh3d@1.0/LoadHunyuan3DPaint`, category `loaders/3d`.

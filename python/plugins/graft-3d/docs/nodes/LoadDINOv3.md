# Load DINOv3 encoder

Read a DINOv3 ViT image encoder folder (Hugging Face layout: config.json and one safetensors file), the image conditioner of TRELLIS.2 (ViT-L/16).

## Inputs

- **folder** (`ModelDir<image_encoder>`)
- **dtype** (`String`, default auto, advanced): auto: fp32, as the release.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **encoder** (`Model<dinov3>`)

Node type `graft.mesh3d@1.1/LoadDINOv3`, category `loaders/3d`.

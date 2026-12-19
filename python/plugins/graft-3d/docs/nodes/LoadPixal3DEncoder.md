# Load Pixal3D encoder

Read the Pixal3D image encoder: DINOv3 ViT-L/16 with the NAF feature upsampler in one safetensors file (dino_v3_L_naf). A DINOv3 file without NAF only serves the sparse-structure stage.

## Inputs

- **file** (`ModelFile<image_encoder>`)
- **dtype** (`String`, default fp32, advanced): DINOv3's precision (the release runs it in fp32); NAF always runs in fp32.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **encoder** (`Model<pixal3d_encoder>`)

Node type `graft.mesh3d@1.0/LoadPixal3DEncoder`, category `loaders/3d`.

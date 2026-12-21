# Load Direct3D-V3

Read the Direct3D-V3 stages (one file each for 512, 1024 and 1536 cells per side; 1.1 or 1.0, bf16, fp16 or the release's fp32, told apart by their shapes) and its image encoder, DINOv3 ViT-H+/16. The cascade runs the stages up to the resolution asked for, so only the 512 stage is required. auto computes in bf16 (1.0: fp16) on a GPU and fp32 on a CPU-only machine. Code and weights MIT; DINOv3 under Meta's DINOv3 licence.

## Inputs

- **512 stage** (`ModelFile<mesh_model>`): The 512 stage file (direct3d_v3_*_512_*).
- **1024 stage** (`ModelFile<mesh_model>`, optional): The 1024 stage file (direct3d_v3_*_1024_*). Needed to refine at 1024 or finer.
- **1536 stage** (`ModelFile<mesh_model>`, optional): The 1536 stage file (direct3d_v3_*_1536_*). Needed to refine at 1536 or finer.
- **encoder** (`ModelFile<image_encoder>`): DINOv3 ViT-H+/16 (dino_v3_vit_h); Direct3D-V3 reads four of its layers.
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<direct3d_v3>`)

Node type `graft.mesh3d@1.0/LoadDirect3DV3`, category `loaders/3d`.

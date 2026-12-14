# TRELLIS.2 (image to 3D)

Microsoft's TRELLIS.2-4B (MIT): an image prompt becomes a sparse voxel structure, then a shape latent and a PBR texture
latent on its voxels. This pack runs the generation stages; the decoders from latents to a mesh and PBR voxels (SC-VAEs)
and the textured GLB export are the next stages.

## Files

| Declared model | File | Size | Folder (any root) |
|---|---|---|---|
| `trellis2-ss-flow` | `ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors` (TRELLIS.2-4B) | 2.58 GB | `mesh_models/` |
| `trellis-ss-decoder` | `ckpts/ss_dec_conv3d_16l8_fp16.safetensors` (TRELLIS-image-large) | 0.15 GB | `mesh_models/` |
| `trellis2-shape-flow-512` / `-1024` | `ckpts/slat_flow_img2shape_dit_1_3B_{512,1024}_bf16.safetensors` | 2.58 GB each | `mesh_models/` |
| `trellis2-tex-flow-512` / `-1024` | `ckpts/slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16.safetensors` | 2.58 GB each | `mesh_models/` |
| `dinov3-vitl16` | DINOv3 ViT-L/16 folder (`config.json`, `model.safetensors`) | 1.21 GB | `image_encoders/` |

The registry recognises the checkpoints by their tensors in any folder (kind `mesh_model`, arch `trellis2`, sub-types
`ss_flow`, `ss_decoder`, `shape_flow`, `tex_flow`) and the DINOv3 folder by its `config.json` (kind `image_encoder`,
arch `dinov3`). Configs come from the tensor shapes; the release's sibling `.json` files are optional. The DINOv3 weights
carry Meta's DINOv3 licence, shown on the download.

## Nodes

| Node | What it does | Defaults (the release's 512 pipeline) |
|---|---|---|
| Load TRELLIS.2 model | one checkpoint, any stage | `auto` precision: bf16 flows and fp16 decoder on a GPU, fp32 on a CPU |
| Load DINOv3 encoder | the image conditioner folder | fp32 |
| TRELLIS.2 encode image | DINOv3 tokens of the object, cropped to its mask and premultiplied | 512 px; `mask_is` object (or background, as Load image's transparency mask) |
| TRELLIS.2 sparse structure | 16^3 flow + decoder to 64^3 occupancy, pooled to the grid | 12 steps, CFG 7.5, rescale 0.7, interval 0.6-1.0, time warp 5, grid 32 |
| TRELLIS.2 shape latent | 32 features per occupied cell | 12 steps, CFG 7.5, rescale 0.5, interval 0.6-1.0, warp 3 |
| TRELLIS.2 texture latent | 32 PBR features per cell from the shape latent | 12 steps, CFG 1.0, interval 0.6-0.9, warp 3 |
| Voxels to mesh, Render mesh preview, Save mesh | look at the structure, save it as GLB / OBJ with a poster | |

Example: `examples/trellis2-structure-512.graft` (the batch proof graph).

## Limits

- Grid 32 feeds the 512 flows, 64 the 1024 flows. The release's 1024 cascade (shape at 512, upsampled by the shape decoder,
  then 1024) needs the shape decoder and arrives with it.
- One object per run (batch 1); background removal is a separate node (the prompt takes the object's mask).
- Each stage takes its own seed; the sparse structure's noise equals the release's for the same seed, later stages draw
  their own.
- Sparse attention is PyTorch SDPA per object (no flash-attention or xformers needed); the 1024 shape stage can reach
  about 50k tokens.
- Watermark: the release applies none, so neither does Graft.

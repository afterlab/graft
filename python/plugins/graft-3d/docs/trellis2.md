# TRELLIS.2 (image to 3D)

Microsoft's TRELLIS.2-4B (MIT): an image prompt becomes a sparse voxel structure, then a shape latent and a PBR texture
latent on its voxels, and the SC-VAE decoders turn them into an O-Voxel: a surface on a grid 16 times finer with PBR
attributes per cell. This pack runs those stages and extracts the raw surface; the cleaned, UV-unwrapped and
texture-baked GLB export is the next stage.

## Files

| Declared model | File | Size | Folder (any root) |
|---|---|---|---|
| `trellis2-ss-flow` | `ckpts/ss_flow_img_dit_1_3B_64_bf16.safetensors` (TRELLIS.2-4B) | 2.58 GB | `mesh_models/` |
| `trellis-ss-decoder` | `ckpts/ss_dec_conv3d_16l8_fp16.safetensors` (TRELLIS-image-large) | 0.15 GB | `mesh_models/` |
| `trellis2-shape-flow-512` / `-1024` | `ckpts/slat_flow_img2shape_dit_1_3B_{512,1024}_bf16.safetensors` | 2.58 GB each | `mesh_models/` |
| `trellis2-tex-flow-512` / `-1024` | `ckpts/slat_flow_imgshape2tex_dit_1_3B_{512,1024}_bf16.safetensors` | 2.58 GB each | `mesh_models/` |
| `trellis2-shape-decoder` | `ckpts/shape_dec_next_dc_f16c32_fp16.safetensors` | 0.95 GB | `mesh_models/` |
| `trellis2-tex-decoder` | `ckpts/tex_dec_next_dc_f16c32_fp16.safetensors` | 0.95 GB | `mesh_models/` |
| `dinov3-vitl16` | DINOv3 ViT-L/16 folder (`config.json`, `model.safetensors`) | 1.21 GB | `image_encoders/` |

The registry recognises the checkpoints by their tensors in any folder (kind `mesh_model`, arch `trellis2`, sub-types
`ss_flow`, `ss_decoder`, `shape_flow`, `tex_flow`, `shape_decoder`, `tex_decoder`) and the DINOv3 folder by its `config.json` (kind `image_encoder`,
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
| TRELLIS.2 decode shape | shape decoder: O-Voxel on the 16x grid (cells, dual vertices, crossed edges, split weights) and its dual-grid surface | vertex and face counts as outputs |
| TRELLIS.2 decode texture | texture decoder on the shape's subdivisions: base colour, metallic, roughness, alpha per cell; the surface with vertex colours | |
| TRELLIS.2 upsample structure | 1024 / 1536 cascade: the shape decoder grows a 512 shape latent's cells, pooled to grid 64 (96) | max 49152 tokens (1536 steps down by 128, never below 1024) |
| Voxels to mesh, Render mesh preview, Save mesh | look at the structure or surface, save it as GLB / OBJ with a poster | |

Examples: `examples/trellis2-structure-512.graft` (structure and latents) and `examples/trellis2-decode-512.graft` (the
whole 512 pipeline to the decoded, vertex-coloured surface; the batch proof graph of the decoders). The 1024 cascade is
encode at 512 and 1024, sparse structure (grid 32), shape latent with the 512 flow, upsample structure, shape latent with
the 1024 flow on the 1024 conditioning, texture latent with the 1024 flow, then both decoders.

## Limits

- Grid 32 feeds the 512 flows, 64 the 1024 flows (directly, or through the cascade).
- The decoded surface is the raw flexible-dual-grid mesh: small holes are not filled and it is not simplified; base colour
  is per vertex (converted from sRGB to linear for glTF), metallic and roughness are vertex attributes. Texture baking is
  the next stage's.
- Sparse convolutions are a PyTorch gather (no FlexGEMM / spconv build needed); at 1024 the shape decoder works on a few
  million cells, so it needs several GB of VRAM in fp16.
- One object per run (batch 1); background removal is a separate node (the prompt takes the object's mask).
- Each stage takes its own seed; the sparse structure's noise equals the release's for the same seed, later stages draw
  their own.
- Sparse attention is PyTorch SDPA per object (no flash-attention or xformers needed); the 1024 shape stage can reach
  about 50k tokens.
- Watermark: the release applies none, so neither does Graft.

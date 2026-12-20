# TRELLIS.2 (image to 3D)

Microsoft's TRELLIS.2-4B (MIT): an image prompt becomes a sparse voxel structure, then a shape latent and a PBR texture
latent on its voxels, and the SC-VAE decoders turn them into an O-Voxel: a surface on a grid 16 times finer with PBR
attributes per cell. This pack runs those stages and exports a game-ready asset: the surface is cleaned, holes are
filled, it is simplified, UV-unwrapped into one atlas and its PBR attributes are baked into textures (plain PyTorch plus
xatlas; no CUDA mesh library and no nvdiffrast).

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
carry Meta's DINOv3 licence, shown on the download. TRELLIS and TRELLIS.2 are MIT. Graft offers each file on the node that
misses it.

## Nodes

| Node | What it does | Defaults (the release's 512 pipeline) |
|---|---|---|
| Load TRELLIS.2 model | one checkpoint, any stage | `auto` precision: bf16 flows and fp16 decoder on a GPU, fp32 on a CPU |
| Load DINOv3 encoder | the image conditioner folder | fp32 |
| TRELLIS.2 encode image | DINOv3 tokens of the object, cropped to its mask and premultiplied | 512 px; `mask_is` object, which fits a background-removal node and Load image's mask of a transparent PNG (background for an inverted mask) |
| TRELLIS.2 sparse structure | 16^3 flow + decoder to 64^3 occupancy, pooled to the grid | 12 steps, CFG 7.5, rescale 0.7, interval 0.6-1.0, time warp 5, grid 32 |
| TRELLIS.2 shape latent | 32 features per occupied cell | 12 steps, CFG 7.5, rescale 0.5, interval 0.6-1.0, warp 3 |
| TRELLIS.2 texture latent | 32 PBR features per cell from the shape latent | 12 steps, CFG 1.0, interval 0.6-0.9, warp 3 |
| TRELLIS.2 decode shape | shape decoder: O-Voxel on the 16x grid (cells, dual vertices, crossed edges, split weights) and its dual-grid surface | vertex and face counts as outputs |
| TRELLIS.2 decode texture | texture decoder on the shape's subdivisions: base colour, metallic, roughness, alpha per cell; the surface with vertex colours | |
| TRELLIS.2 upsample structure | 1024 / 1536 cascade: the shape decoder grows a 512 shape latent's cells, pooled to grid 64 (96) | max 49152 tokens (1536 steps down by 128, never below 1024) |
| TRELLIS.2 textured mesh | the release's GLB export of an O-Voxel: clean-up (degenerate and duplicate faces, floaters), sheets taken apart where more than two faces share an edge, consistent outward winding, hole filling, quadric simplification, UV atlas (xatlas, or a box projection for a surface of many loose sheets), base colour + alpha and metallic-roughness textures baked from the cells | 500,000 faces, 2048 px textures, holes up to 0.03 perimeter, double-sided |
| Clean up mesh | the same clean-up and simplification for any untextured mesh (vertex colours and attributes follow) | 200,000 faces |
| Voxels to mesh, Render mesh preview, Save mesh | look at the structure or surface, save it as GLB / OBJ with a poster | |

Template: **TRELLIS.2 photo to textured 3D model** (`assets/templates/trellis2-image-to-3d.graft`), which starts from a picture
of a boot (pick your own photo instead): BiRefNet cuts the object out, then the 512 pipeline to a textured GLB.

Examples (in `python/plugins/graft-3d/examples/`, from a PNG with a transparent background): `trellis2-structure-512.graft`
(structure and latents), `trellis2-decode-512.graft` (the whole 512 pipeline to the decoded, vertex-coloured surface),
`trellis2-image-to-glb-512.graft` (image to a textured GLB: the decoders, then TRELLIS.2 textured mesh and Save mesh) and
`trellis2-image-to-glb-1024.graft` (the same through the 1024 cascade, for finer shape and texture). The 1024 cascade is
encode at 512 and 1024, sparse structure (grid 32), shape latent with the 512 flow, upsample structure, shape latent with
the 1024 flow on the 1024 conditioning, texture latent with the 1024 flow, then both decoders.

## Limits

- Grid 32 feeds the 512 flows, 64 the 1024 flows (directly, or through the cascade).
- Decode texture's own surface is the raw flexible-dual-grid mesh (vertex colours, converted from sRGB to linear for
  glTF; metallic and roughness as vertex attributes). TRELLIS.2 textured mesh gives the finished asset: base colour is an
  sRGB texture with alpha, metallic-roughness uses glTF's packing (G roughness, B metallic).
- The export follows the release's default path (no remeshing): only simple holes (one boundary loop) are filled, with a
  fan around the loop's centre, and the rim of a loose scrap is left open. Simplification collapses edges by quadric error in
  parallel rounds on the CPU or GPU and reaches the face target also on surfaces of many loose sheets.
- A closed surface is unwrapped by xatlas, on the CPU and in a process of its own, so Stop works while it runs (2.5 s for 500,000 faces;
  after a minute it is stopped and the next method takes over). A surface with more than one open edge per 100 faces is unwrapped by box
  projection, in well under a second. That was so for the boot, the robot and the fox: the model looks right, but the atlas has
  thousands of small charts, which makes it hard to paint on by hand, and folds that lie over each other share texels.
- Sparse convolutions are a PyTorch gather (no FlexGEMM / spconv build needed); at 1024 the shape decoder works on a few
  million cells and is one of the steps that need the most memory.
- One object per run (batch 1); background removal is a separate node (the prompt takes the object's mask).
- Each stage takes its own seed and draws its noise after the stages before it. With one seed for all stages, as in the template, the
  noise comes in the release's order.
- Sparse attention is PyTorch SDPA per object (no flash-attention or xformers needed); the 1024 shape stage can reach
  about 50k tokens.
- Fur is weak, and that is the model's own limit: on the fox photo the official networks and sampler, run on the same noise, give the same
  loose sheets of fur, the same reddish colour and the same cut tail as Graft does ([#159](https://github.com/afterlab/graft/issues/159)).
  The 1024 cascade (`trellis2-image-to-glb-1024.graft`), which is also the release's default, gives much better fur and colours than the
  512 template, and another seed can help as much. The tail is cut where a long object reaches the edge of the model's cube.
  [Pixal3D](pixal3d.md) gave a clearly better fox. Solid objects come out well.
- Sides the photo does not show are guessed: a tin robot got a ragged grey box on its back.
- Watermark: the release applies none, so neither does Graft.

## Checked

The GLB files pass the Khronos glTF validator with no errors, and the OBJ export with its textures was run too. With a VRAM budget of 12 GB
the 1024 example ran out of memory once in decode shape; Graft moved the idle models off the card, tried again by itself and finished (48 s
in all). The 1536 cascade was not run.

## Measured for 0.1.0

The release files; a GLB has 500,000 faces and 2048 px textures. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [TRELLIS.2 photo to textured 3D model](../../assets/templates/trellis2-image-to-3d.graft) | GLB | 13 s (4.6 s) | 12.4 GB | 13 s, 9.9 GB | 19 s, 5.9 GB |
| [TRELLIS.2 image to decoded 3D surface (512)](../../python/plugins/graft-3d/examples/trellis2-decode-512.graft) | GLB | 9.6 s (5.7 s) | 11.1 GB | – | – |
| [TRELLIS.2 image to sparse structure and latents (512)](../../python/plugins/graft-3d/examples/trellis2-structure-512.graft) | GLB | 4.3 s (2.4 s) | – | – | – |
| [TRELLIS.2 image to textured GLB (1024 cascade)](../../python/plugins/graft-3d/examples/trellis2-image-to-glb-1024.graft) | GLB | 46 s (28 s) | 17.9 GB | – | – |
| [TRELLIS.2 image to textured GLB (512)](../../python/plugins/graft-3d/examples/trellis2-image-to-glb-512.graft) | GLB | 14 s (5.6 s) | 12.3 GB | – | – |

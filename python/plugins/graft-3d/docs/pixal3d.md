# Pixal3D (image to 3D)

TencentARC's Pixal3D (MIT) turns one picture of an object, or several views of it, into a 3D model whose front lines up with the
picture's pixels: every occupied voxel reads the image features at the place where the camera sees it. It uses the structure,
shape and texture latents of [TRELLIS.2](trellis2.md) with its own flow models, and TRELLIS.2's decoders turn the result into a
surface. Pack `graft.mesh3d` (`python/plugins/graft-3d`), category 3D > Pixal3D.

## Files

| Declared model | File | Size | What |
|---|---|---|---|
| `pixal3d-bf16` | `pixal3d_bf16.safetensors` (Comfy-Org/Pixal3D) | 11.0 GB | every stage for one picture |
| `pixal3d-multiview-bf16` | `pixal3d_multiview_bf16.safetensors` | 11.0 GB | every stage for several views |
| `pixal3d-dinov3-naf` | `dino_v3_L_naf_fp32.safetensors` | 1.2 GB | DINOv3 ViT-L/16 with the NAF upsampler, the image encoder |
| `trellis-ss-decoder` | `ss_dec_conv3d_16l8_fp16.safetensors` (TRELLIS) | 0.15 GB | structure decoder, shared with TRELLIS.2 |
| `trellis2-shape-decoder`, `trellis2-tex-decoder` | `shape_dec_next_dc_f16c32_fp16.safetensors`, `tex_dec_next_dc_f16c32_fp16.safetensors` (TRELLIS.2) | 0.95 GB each | shape and texture decoders, shared with TRELLIS.2 |

Graft offers each of them on the node that misses it. The Pixal3D files are recognised by their tensors in any folder (kind
`mesh_model`, arch `pixal3d`). The release's own files with one stage each (TencentARC/Pixal3D `ckpts/`, float32, `_mv` for
several views) load too; the int8 `convrot` files do not.

Licences: Pixal3D, TRELLIS and TRELLIS.2 are MIT and NAF is Apache-2.0. The DINOv3 weights carry Meta's DINOv3 License.

## Nodes

| Node | What it does | Defaults (the release's) |
|---|---|---|
| Load Pixal3D model | one stage of a file: `ss_flow`, `shape_512`, `shape_1024` or `tex_1024`; pick it for the file with all stages | `auto` precision |
| Load Pixal3D encoder | the DINOv3 and NAF file | fp32 |
| Pixal3D image prompt | one picture and its mask, cropped to a square around the object (1.1 times its box) on black | field of view 49.13 degrees |
| Pixal3D multi-view prompt | views of one object, the main one first, with their azimuths and elevations on one orbit; the views are used as they are framed | azimuths 0, 90, 180, 270; field of view 20 degrees; distance 0 = the object fills the frame |
| Pixal3D sparse structure | which cells of a 32^3 grid the object fills | 12 steps, CFG 7.5, rescale 0.7, interval 0.6-1, time warp 5 |
| Pixal3D shape latent | the shape on those cells: the 512 stage, and the 1024 stage on the grown cells | 12 steps, CFG 7.5, rescale 0.5, interval 0.6-1, time warp 3 |
| Pixal3D texture latent | the texture from the 1024 shape | 12 steps, CFG 1, interval 0.6-0.9, time warp 3 |

The latents are those of TRELLIS.2, so its nodes follow: upsample structure, decode shape, decode texture and textured mesh.
The image size and the NAF size follow the stage (advanced `image_size` and `upsample`, 0 = these): structure 512 px without NAF,
shape 512 at 512 px with NAF 512, shape 1024 at 1024 px with NAF 512, texture 1024 px with NAF 1024.

## Workflows

- Template **Pixal3D photo to textured 3D model** (`assets/templates/pixal3d-image-to-3d.graft`): BiRefNet cuts the object out of a
  photo, then the 1024 cascade.
- `python/plugins/graft-3d/examples/pixal3d-image-1024.graft`: a PNG with a transparent background.
- `python/plugins/graft-3d/examples/pixal3d-multiview-1024.graft`: the four example views of the release (MIT).

All three save the decoder's full surface with its colours on the vertices. For a lighter mesh with texture files, put **TRELLIS.2
textured mesh** between decode texture (its `ovoxel` output) and Save mesh: it cleans, simplifies, unwraps and bakes.

## Limits

- The camera is not estimated (the release uses MoGe-2 for that). Set the field of view: near 49 degrees for a photo, near 20 for a
  render or a telephoto shot.
- Several views must lie on one orbit around the object, and you give their angles.
- One object per run. Removing the background is a node of its own.
- The texture model is made for the cells of the cascade (64^3 to 96^3); on the 512 cells its result is only a check.
- No watermark: the release adds none.

## Checked

<!-- N2: confirm after card run -->
`python -m graft_core_dev.check_family pixal3d` (tiny weights and captured file headers) and
`python -m graft_3d.pixal3d.oracle <Pixal3D checkout> <NAF checkout>` (the same numbers as the official code, on the CPU).

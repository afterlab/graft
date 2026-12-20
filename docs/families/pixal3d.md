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
| Pixal3D image prompt | one picture and its mask (`mask_is` object: from a background-removal node, or Load image with a transparent PNG), cropped to a square around the object (1.1 times its box) on black | field of view 49.13 degrees (of the crop); 20 in the template |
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

All three save a textured mesh: **TRELLIS.2 textured mesh** cleans the decoder's surface, simplifies it to 500,000 faces, unwraps it and bakes
2048 px textures. For the full surface with its colours on the vertices, connect the `mesh` output of decode texture to Save mesh.

## Limits

- The camera is not estimated, so set the field of view. (The release estimates it with MoGe-2, whose weights are for non-commercial use
  only.) It is the angle of the square cropped around the object, as in the release, not of the whole photo: 10 to 20 degrees for a render,
  a telephoto shot or a product picture; for a phone photo about 40 when the object fills half of its width and 25 when it fills a third.
  The template and the one-picture example use 20; the node's own default stays at the release's 49.13, so saved workflows keep
  their meaning. Too wide a value bends the object and can leave loose parts: a tin robot got a clump floating above its head at 49.13
  degrees and none at 20 ([#160](https://github.com/afterlab/graft/issues/160)).
- A model from one picture stands as the camera saw it: when the photo looks down on the object, the model is tilted.
- The four-view example has a small cracked patch on one cheek (also in #160).
- Several views must lie on one orbit around the object, and you give their angles.
- One object per run. Removing the background is a node of its own.
- The texture model is made for the cells of the cascade (64^3 to 96^3); on the 512 cells its result is only a check.
- No watermark: the release adds none.

## Measured

On an RTX 4090 (24 GB), from the picture to the saved GLB with 500,000 faces and 2048 px textures, all through the 1024 cascade. Memory is the
peak of Graft's worker on the card.

| Run | Time | Memory | With a 12 GB budget |
|---|---|---|---|
| the template, a photo of a fox | 23 s | 17.9 GB | not run |
| one picture of a tin robot, 20 degrees | 23 s | 15.2 GB | not run |
| one picture, the example | 42 s | 18.5 GB | 41 s, 12.3 GB |
| four views, the example | 58 s | 20.0 GB | 59 s, 11.8 GB |

With the 12 GB budget the four-view run ran out of memory once in decode texture; Graft moved the idle models off the card and tried again
by itself. The budgets were set on the 24 GB card; a real 12 GB card was not tried and has nothing to spare here. The GLB files pass
the Khronos glTF validator with no errors.

## Checked against the official code

`python -m graft_core_dev.check_family pixal3d` (tiny weights and captured file headers) and
`python -m graft_3d.pixal3d.oracle <Pixal3D checkout> <NAF checkout>` (the same numbers as the official code, on the CPU).

## Measured for 0.1.0

The release files in bf16. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [Pixal3D photo to textured 3D model](../../assets/templates/pixal3d-image-to-3d.graft) | GLB | 24 s (7.5 s) | 17.9 GB | 24 s, 8.7 GB |
| [Pixal3D four views to textured mesh (1024 cascade)](../../python/plugins/graft-3d/examples/pixal3d-multiview-1024.graft) | GLB | 57 s (33 s) | 20.0 GB | – |
| [Pixal3D image to textured mesh (1024 cascade)](../../python/plugins/graft-3d/examples/pixal3d-image-1024.graft) | GLB | 43 s (27 s) | 18.9 GB | – |

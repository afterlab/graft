# Direct3D-V3 (refine a 3D model)

DreamTechAI's Direct3D-V3 (MIT) takes a coarse 3D model of an object and a picture of it from the same view, and makes the model
again with fine detail: seams, laces, engravings and small ridges that the coarse model lacks. A sparse diffusion transformer
predicts the signed distance of every occupied 8^3 patch of a 512, 1024 or 1536 grid straight from noise, guided by DINOv3
features of the picture; marching cubes and hole filling turn it into a surface, and each stage refines the last one's.
Pack `graft.mesh3d` (`python/plugins/graft-3d`), category 3D > Direct3D-V3. The coarse model comes from any node; the template
uses [TRELLIS.2](trellis2.md).

## Files

| Declared model | File (Comfy-Org/Direct3D-v3) | Size | What |
|---|---|---|---|
| `direct3d-v3-1.1-512` | `direct3d_v3_1.1_512_bf16.safetensors` | 3.0 GB | the 512 stage, needed for every run |
| `direct3d-v3-1.1-1024` | `direct3d_v3_1.1_1024_bf16.safetensors` | 3.0 GB | the 1024 stage |
| `direct3d-v3-1.1-1536` | `direct3d_v3_1.1_1536_bf16.safetensors` | 3.0 GB | the 1536 stage |
| `direct3d-v3-dinov3-vith16plus` | `dino_v3_vit_h_bf16.safetensors` | 1.7 GB | DINOv3 ViT-H+/16, the image encoder |

Graft offers each of them on the node that misses it. The stage files are recognised by their tensors in any folder (kind
`mesh_model`, arch `direct3d_v3`); the slot decides the stage and the shapes the version: 1.1 (22 blocks) and 1.0
(17 blocks), in bf16, fp16 or the release's float32 `model.safetensors`. A file whose name says another stage than its slot is
refused. The int8 `convrot` files do not load (scaled int8 weights).

Licences: Direct3D-V3's code and weights are MIT. The DINOv3 weights carry Meta's DINOv3 License.

## Nodes

| Node | What it does | Defaults (the release's) |
|---|---|---|
| Load Direct3D-V3 | the stage files (512 required, 1024 and 1536 when the run goes that far) and the DINOv3 file | `auto`: bf16 on a GPU (1.0 files: fp16), fp32 on a CPU-only machine |
| Direct3D-V3 refine mesh | the picture, its mask, the coarse mesh and the last stage (512, 1024 or 1536) to a mesh | 15 steps and CFG 4 per stage, guidance while 0.1 < t < 0.9, seed 2026, max_tokens 150,000, simplified to 2,000,000 faces |

The coarse mesh must line up with the picture: y up, its front towards the viewer (TRELLIS.2's meshes are). It is centred and
scaled into the grid; when a stage would take more than `max_tokens` patches, the mesh is shrunk by 1 % at a time until it fits.
The picture is cut to its mask, put on grey, padded to a white square and read at the stage's size. The result is y-up in the
unit cube, without colours. `target_faces` 0 keeps every face (a 1024 run makes about five to seven million).

## Workflows

- Template **Direct3D-V3 photo to detailed 3D model** (`assets/templates/direct3d-v3-image-to-3d.graft`): BiRefNet cuts the
  object out of a photo, TRELLIS.2 makes the coarse mesh at 512, Direct3D-V3 refines it at 512 and 1024, and the GLB is saved.
- `python/plugins/graft-3d/examples/direct3d-v3-clay-render.graft`: the release's recommended reference. Qwen-Image 2.1 Turbo
  redraws the object as a white clay render with the release's prompt, and Direct3D-V3 refines TRELLIS.2's mesh guided by it.
  Qwen-Image 2.1 Turbo is under the Qwen Research License, for non-commercial use only.

## Limits

- One view: the picture shows one side of the object; the sides it does not show get their detail from the model alone.
- The detail follows the picture. A photo's colours and prints can turn into relief, and smooth shading gives a smoother
  surface; a clay render or a normal map of the same view gives the most relief (the release's own advice).
- The coarse mesh decides the shape: what it lacks, such as a missing handle, does not appear.
- No textures; the release makes none.
- A 1536 stage takes about 2.25 times the patches of 1024 (the surface grows with the square of the grid); lower `max_tokens`
  when memory runs short.
- No watermark: the release adds none.

## Checked against the official code

`python -m unittest test_direct3d` in `python/graft-worker/tests` compares the network with the release's own code
(`oracle_direct3d.py`, flash-attention replaced by a plain softmax) on random weights, and checks the voxelisation, sparse
marching cubes and hole filling on a cube and a thin sheet. `python -m graft_core_dev.check_family direct3d_v3` runs tiny
weights through the nodes and dry-loads the captured headers of the real files. The release's example (picture 6 with its coarse
mesh) refined at 1024 shows armour and face detail like the results on the project page, which does not show this object.

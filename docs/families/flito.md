# Apple FLiTo (picture to 3D splat and 3D model)

Apple's FLiTo ("FLiTo: Fast High-Fidelity 3D Generation via Image Supervision", ICLR 2027) turns one picture of an object into its
3D shape and look in one step: DINOv2-L with registers reads the cut-out picture at 518 x 518, a mean-flow transformer generates
8,192 LiTo latent tokens from noise in a single step, and LiTo's decoders turn them into about 850,000 3D Gaussians whose colour
changes with the view, or into a surface mesh (FlexiCubes) coloured from those Gaussians. The splat is a
[Gaussian splat](../gaussian-splats.md): it opens in the splat viewer, renders with Render splat and saves as PLY or SPZ; the mesh saves as GLB.
Pack `graft.mesh3d` (`python/plugins/graft-3d`), categories 3D > Splat and 3D > Mesh; the loader is in Loaders > 3D.

## Files

Graft reads the diffusers folder `flito_1step_diffusers` (OzzyGT/flito_1step_diffusers on Hugging Face, the conversion of Apple's
`flito_1step.ckpt`), placed as one folder in `mesh_models`. Graft offers it on Load Apple FLiTo when it is missing.

| Part (folder inside `flito_1step_diffusers`) | Size | What |
|---|---|---|
| `transformer` | 2.9 GB | the one-step generator of the latent tokens |
| `image_encoder` | 1.2 GB | DINOv2-L with registers |
| `image_adapter` | 3.2 MB | the picture's own patches and the prefix tokens beside DINOv2's |
| `voxel_decoder`, `occupancy_decoder` | 212 MB, 295 MB | the latent tokens to the 64^3 grid of occupied cells |
| `gaussian_decoder` | 309 MB | 64 Gaussians in each occupied cell, spherical harmonics of degree 3 |
| `mesh_voxel_decoder`, `mesh_decoder` | 212 MB, 306 MB | the cells of the surface, refined twice to 256^3, and FlexiCubes' fields |

Together 5.5 GB; each part has its `config.json`, and `modular_model_index.json` is at the top. Each part's class, weights,
shapes and stored precision (bf16 or fp32) are checked against the network before anything loads; a part that is missing, of another
model or of another precision is refused with a sentence that names it. A folder without the two mesh parts still makes splats.

Apple's own release (apple/FLiTo) is PyTorch Lightning checkpoints: `flito_1step.ckpt` (4.1 GB), `flito_4step_dmdinit.ckpt`
(3.6 GB), `flito_4step_mfinit.ckpt` (4.1 GB), `flito_teacher_fm.ckpt` (3.6 GB), `flito_teacher_meanflow.ckpt` (7.0 GB),
`flito_4step_dmdinit_stage1.ckpt` (8.6 GB), `lito_new.ckpt` and `lito_new_ft_voxel.ckpt` (1.1 GB each) and `lito_ovoxel_head.ckpt`
(330 MB). They are pickles of the training state, and Graft does not open them: in `mesh_models` they are listed as Apple FLiTo, not
usable, with a sentence that names the folder to use instead, and Load Apple FLiTo refuses them the same way.

Licences: the weights are under Apple's Machine Learning Research Model License<sup>NC</sup>: research only, not for commercial use,
outputs included. DINOv2 is Apache-2.0; the occupancy decoder follows TRELLIS (MIT). The code Graft adapted is OzzyGT's FLiTo
blocks (Apache-2.0) with NVIDIA's FlexiCubes (Apache-2.0); see [SOURCE.md](../../python/plugins/graft-3d/src/graft_3d/flito/SOURCE.md). The templates cut the object out with
Graft's BiRefNet (MIT) rather than the demo's RMBG-2.0 (non-commercial, gated).

## Nodes

| Node | What it does | Defaults (the release's) |
|---|---|---|
| Load Apple FLiTo | the model folder to the networks | auto: bf16 on a graphics card, fp32 on the CPU; or bf16 or fp32 |
| Image to splat (FLiTo) | a picture and its mask (the object's alpha) to a splat, and the number of Gaussians | seed 42, fill ratio 0.8, occupancy threshold 0.5 |
| Image to mesh (FLiTo) | a picture and its mask to a coloured mesh, and the number of faces | as above |

The mask comes from Remove background (BiRefNet), or from Load image when the picture is a PNG that is already cut out. FLiTo sees
the object on black: the square around the picture's centre that the object fills to the fill ratio is cut out and shrunk to
518 x 518 (an area resize), with the mask as the fourth channel. The seed draws the noise on the CPU, so a seed gives the same
object on any graphics card. The 1-step model takes one step; there is no steps input.

Both results are in OpenGL axes, upright (y up), with the picture's camera in front: the splat viewer opens the splat from the
picture's viewpoint, and the GLB stands up and faces as the picture does. Each Gaussian's rotation and its spherical harmonics are
turned with it, so it shows the same colours from the turned directions. Each corner of the mesh takes the opacity-weighted colour of
its 8 nearest Gaussians (their base colour, without the view-dependent part).

## Workflows

- Template **Apple FLiTo photo to 3D splat** (`assets/templates/flito-image-to-splat.graft`): BiRefNet cuts the object out, FLiTo,
  Preview splat, Save splat (PLY with a poster) and a 120-frame turn around it saved as a video.
- Template **Apple FLiTo photo to 3D model** (`assets/templates/flito-image-to-mesh.graft`): BiRefNet, FLiTo's mesh, Save mesh (GLB
  with a poster).
- `python/plugins/graft-3d/examples/flito-cut-out-png.graft`: a PNG that is already cut out, its alpha as the mask, one FLiTo load
  for both the splat (PLY) and the 3D model (GLB).

## Memory

On a 24 GB card, in bf16 (the weights are 2.7 GB): Image to splat used at most 3.6 GB (torch's peak) and the 120-frame turn of
the splat template at 720 x 720 5.6 GB; Image to mesh used at most 8.2 GB. With the VRAM budget set to 12 GB both templates ran at
the same peaks. With it set to 8 GB the splat template ran at the same peaks, and the mesh template streamed part of the transformer
through the card and used at most 6.8 GB, with the same number of faces. With only torch's allocator limited to 8 GB, and the VRAM
budget left at the whole card, the mesh template ran out of memory: on a smaller card, set the VRAM budget to the card's size.

## Limits

- One picture of one object, cut out. What the picture does not show (the back) is guessed.
- The object should be near the picture's centre: the square that is cut out is centred on it.
- The 64^3 grid of cells limits the detail: the splat has 64 Gaussians in each occupied cell, the mesh's surface is refined to
  256^3.
- The mesh's colours are vertex colours from the Gaussians' base colour, with no texture.
- Only the 1-step model: the 4-step and teacher models exist only as Apple's Lightning checkpoints.

## Checked against the port

`python -m unittest test_flito` in `python/graft-worker/tests` compares the networks with OzzyGT's FLiTo blocks (`oracle_flito.py`,
cut down) on tiny random weights in float64: the picture's preparation, the whole pipeline to Gaussians, and the mesh. It also
checks the turn into Graft's frame, the folder the loader takes or refuses (Apple's Lightning files among them) and the nodes.
`python -m graft_core_dev.check_family flito` runs the nodes on a tiny folder laid out as the release's, also with every block of
the networks streamed (`graft_core_dev.streamed flito`). On the real weights in fp32, Graft and the port gave the same Gaussians
bit for bit from the same noise. The published example (the mushroom house at seed 42, bf16) gave 863,040 Gaussians against the
published 867,968, and splat and mesh renders that match the published ones; with Graft's own seed 42 the template gave a mushroom
house of the same look.

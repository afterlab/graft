# graft.mesh3d: 3D for Graft

Built-in pack for 3D outputs and image-to-3D models.

- **Mesh value** `Opaque<graft.mesh3d.mesh>`: vertices, faces, optional normals, UVs, vertex colours, PBR textures
  (base colour, metallic-roughness, normal, occlusion, emissive) and named vertex attributes; z-up or y-up.
- **Save mesh**: GLB (glTF 2.0 binary, embedded PNG textures, PBR material) or OBJ (with .mtl and PNG textures), plus a
  PNG poster beside it. The mesh viewer opens both.
- **Render mesh preview**: a poster or a turntable as an image batch (CPU or GPU, no graphics API).
- **Splat value** `Opaque<graft.mesh3d.splat>` (`src/graft_3d/splat`): 3D Gaussians with their axis convention and up vector;
  **Load splat** and **Save splat** read and write the standard 3DGS binary PLY and SPZ, **Preview splat** shows one in the splat
  viewer, **Render splat** draws pictures and orbit videos with a pure PyTorch rasteriser (adapted from gsplat, Apache-2.0; CPU or
  GPU). See [docs/gaussian-splats.md](../../../docs/gaussian-splats.md).
- **Apple Sharp** (`src/graft_3d/sharp`, code adapted from apple/ml-sharp under Apple's sample code licence; weights for research
  only): one photo to about 1.2 million Gaussians in metres in one pass, **Load photo and focal length** (EXIF), and **Render splat
  camera move** (the release's camera moves by real distances). See [docs/sharp.md](docs/sharp.md).
- **Apple FLiTo** (`src/graft_3d/flito`, code adapted from OzzyGT's FLiTo blocks and NVIDIA's FlexiCubes, both Apache-2.0; weights
  for research only): one cut-out picture to about 850,000 view-dependent Gaussians, or to a mesh coloured from them, in one step,
  from the diffusers folder `flito_1step_diffusers`. See [docs/flito.md](docs/flito.md).
- **Splat training** (`src/graft_3d/splat`: `train.py`, `mcmc.py`, `renders.py`; gsplat's MCMC strategy adapted, Apache-2.0, and
  ComfyUI-H3-Splat's recipe, MIT): **Train splat** fits MCMC Gaussians to frames with the cameras of Solve cameras (graft.control,
  Depth Anything 3), **Fine-tune splat** goes on with new frames, and **Render splat camera rings**, **Render splat camera guides**
  and **Splat reference views** give the pictures of the next stage. See [docs/splat-training.md](docs/splat-training.md).
- **Voxels to mesh**: the blocky surface of a voxel set (`Opaque<graft.mesh3d.voxels>`).
- **Clean up mesh**: remove degenerate, duplicate and non-manifold faces and floating parts, wind faces outwards, fill
  small holes and simplify to a face budget (quadric edge collapses), in plain PyTorch.
- **TRELLIS.2** (`src/graft_3d/trellis2`, MIT): DINOv3 image conditioning, sparse structure, shape and texture latents,
  the SC-VAE decoders to an O-Voxel (`Opaque<graft.mesh3d.ovoxel>`) with its dual-grid surface and PBR attributes, and the
  1024 cascade, and the textured GLB export (clean-up, simplification, xatlas UV atlas, PBR textures baked from the
  O-Voxel). Sparse convolutions are plain PyTorch. See [docs/trellis2.md](docs/trellis2.md).
- **Direct3D-V3** (`src/graft_3d/direct3d`, MIT): refines a coarse mesh with a picture of the same view through the 512 / 1024 /
  1536 sparse SDF cascade (voxelisation, x0 sampler, sparse marching cubes and hole filling in plain PyTorch). See
  [docs/direct3d-v3.md](docs/direct3d-v3.md).

Every `nodes` module under `src/graft_3d` is loaded, so a model folder (`hunyuan3d/`, `pixal3d/`, `direct3d/`, `sharp/`, `flito/`) adds its nodes without
an edit here. Checks: `python -m graft_core_dev.check_family trellis2` (tiny weights) and
`python -m graft_3d_dev.oracle_trellis2 <TRELLIS.2 checkout>` (differential against the official code on the CPU).

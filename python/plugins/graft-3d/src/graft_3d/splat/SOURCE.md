# Splat value, files and rasteriser: sources

| File | What | Source |
| --- | --- | --- |
| `value.py` | the `graft.mesh3d.splat` value, axis conventions, framing | Graft's own |
| `ply.py` | the 3DGS binary PLY layout | Graft's own code; the property names and their order are those of the 3DGS release (graphdeco-inria/gaussian-splatting, `save_ply`), read for the layout only |
| `spz.py` | SPZ versions 1 to 3 | Graft's own code after the format of nianticlabs/spz (MIT): header, column order, the fixed-point positions, the colour scale 0.15, the scale and opacity encodings, the smallest-three quaternions of version 3, the 5/4-bit SH quantisation and the OpenGL (RUB) axes |
| `mcmc.py` | MCMC densification: relocating dead Gaussians onto live ones (the relocation kernel of equation 9 with its binomial table), adding up to the cap, noise on the centres, the optimisers' state reset | adapted from nerfstudio-project/gsplat 1.5.3, `gsplat/strategy/mcmc.py`, `gsplat/strategy/ops.py` and the CUDA relocation kernel (`gsplat/cuda/csrc/relocation.cu`, here in PyTorch), Apache-2.0 |
| `train.py` | training and fine-tuning: frames from disk, rows differentiated band by band, losses, regularisation, pose refinement, held-out PSNR, pruning, the upright frame with turned spherical harmonics | Graft's own code after the behaviour of tazmannner/ComfyUI-H3-Splat `scripts/train_gsplat_v2.py` (MIT): learning rates, loss weights, schedule, MCMC settings, the held-out frames, the pruning limits and the upright frame |
| `cameras.py` | frame cameras for the rasteriser, rodrigues, slerp, ring resampling, the subject's frame (up, front, distance) and look-at cameras | Graft's own code after ComfyUI-H3-Splat (MIT): the up from the first video's cameras, the azimuths counted as its nodes do |
| `renders.py` | camera rings with the waving head orbit, the high, overhead and low guide orbits in depth clay or colour with their stills, the reference views, the face crop and grids, the check sheet | Graft's own code after the behaviour of ComfyUI-H3-Splat's `H3RenderSplatOrbit`, `H3SplatCameraGuides` and `H3SplatReferenceViews` (MIT): ring counts and elevations, distances, sizes, shades and the grey backgrounds |
| `nodes.py` (Save cameras, Load cameras) | the cameras of a run in a safetensors file: the tensors and a JSON metadata entry `cameras` (format `graft.core.cameras`) | Graft's own |
| `rasterize.py` | projection, footprints, SH colours, compositing | adapted from nerfstudio-project/gsplat, `gsplat/cuda/_torch_impl.py` (`_quat_scale_to_covar_preci`, `_persp_proj`, `_fully_fused_projection`, `_eval_sh_bases_fast` and the compositing rules of its rasteriser: alpha cap 0.999, 1/255 skip, 1e-4 stop), Apache-2.0; the compositing by sorted (pixel, Gaussian) pairs in bands of rows is Graft's own |

gsplat is Apache-2.0 (Copyright 2023 nerfstudio team); its LICENSE applies to the adapted parts of `rasterize.py` and `mcmc.py`.
ComfyUI-H3-Splat is MIT (tazmannner); its behaviour is followed, no file is copied. `graft_3d_dev/oracle_mcmc.py` (tests only) is
generated from the gsplat 1.5.3 copy vendored by ComfyUI-H3-Splat by `make_oracle_mcmc.py`, Apache-2.0. The SH constants are
those of the real spherical harmonics as 3DGS uses them.

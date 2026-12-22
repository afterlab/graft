# Splat value, files and rasteriser: sources

| File | What | Source |
| --- | --- | --- |
| `value.py` | the `graft.mesh3d.splat` value, axis conventions, framing | Graft's own |
| `ply.py` | the 3DGS binary PLY layout | Graft's own code; the property names and their order are those of the 3DGS release (graphdeco-inria/gaussian-splatting, `save_ply`), read for the layout only |
| `spz.py` | SPZ versions 1 to 3 | Graft's own code after the format of nianticlabs/spz (MIT): header, column order, the fixed-point positions, the colour scale 0.15, the scale and opacity encodings, the smallest-three quaternions of version 3, the 5/4-bit SH quantisation and the OpenGL (RUB) axes |
| `rasterize.py` | projection, footprints, SH colours, compositing | adapted from nerfstudio-project/gsplat, `gsplat/cuda/_torch_impl.py` (`_quat_scale_to_covar_preci`, `_persp_proj`, `_fully_fused_projection`, `_eval_sh_bases_fast` and the compositing rules of its rasteriser: alpha cap 0.999, 1/255 skip, 1e-4 stop), Apache-2.0; the tiled dense compositing is Graft's own |

gsplat is Apache-2.0 (Copyright 2023 nerfstudio team); its LICENSE applies to the adapted parts of `rasterize.py`. The SH constants are
those of the real spherical harmonics as 3DGS uses them.

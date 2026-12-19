# Pixal3D in graft.mesh3d: sources

Code and weights checked before the port: TencentARC/Pixal3D (GitHub, commit f7cf38429b0bd264f1995f0f8743a88b1c728b94) is
MIT (LICENSE, NOTICE: "code, parameters, weights" under MIT); the Hugging Face release TencentARC/Pixal3D (revision
b0cb2e1b794cab9aa0ac38a95d794a4d9337437f) is MIT; the repackaged files Comfy-Org/Pixal3D (revision
18e1dedea2294d98e81a74897e6e760fb268ac07) are MIT for the Pixal3D networks, the DINOv3 License for the DINOv3 part of
`dino_v3_L_naf_fp32` and Apache-2.0 for its NAF part. NAF (valeoai/NAF, commit 37f2dfc180f2de53d98bd601109c0da0dd6b0f43)
is Apache-2.0 except `src/layers/rope.py` (DINOv3 License header), which is not copied.

| File | Ported from | Licence |
|---|---|---|
| `camera.py` | Pixal3D `trainers/flow_matching/mixins/image_conditioned_proj.py` (`project_points_to_image_batch`, `sample_features`, `ProjGrid`, `ProjGridMV`, `compute_relative_calc_mat`) and `inference.py` (`compute_f_pixels`, `distance_from_fov`) | MIT |
| `encoder.py` | Pixal3D `DinoV3ProjFeatureExtractor`, `DinoV3ProjMultiViewFeatureExtractor` (same file); DINOv3 itself is transformers' `dinov3_vit` (Apache-2.0) read as in `graft_3d.trellis2.dino` | MIT |
| `flow.py` | Pixal3D `modules/attention/proj_attention.py`, `modules/sparse/attention/proj_attention.py`, the `proj` paths of `models/{sparse_structure_flow,structured_latent_flow}.py` and `modules/{transformer,sparse/transformer}/modulated.py` (the rest of the network is `graft_3d.trellis2`) | MIT |
| `naf.py` | NAF `src/model/naf.py`, `src/layers/{attentions,convolutions}.py`; the rotary embedding written from its description | Apache-2.0 |
| `nodes.py` | the cascade of Pixal3D `pipelines/pixal3d_image_to_3d.py` and `pixal3d_mv_image_to_3d.py`, the preparation of `preprocess_image` and `inference_mv.py` (`to_cond_tensor`), the stage settings of `IMAGE_COND_CONFIGS` | MIT |
| `configs/pipeline.json` | the sampler parameters and latent normalisation of the release's `pipeline.json` (`pipeline_mv.json` is identical) | MIT |
| plugin `examples/input/mv/` | the release's `assets/mv_images/example` views, 512 px | MIT |

Changes from upstream:
- Projected features are computed only at the occupied cells (the release builds the whole `grid`^3 map, then indexes
  it), and NAF only at the output pixels those cells read; the values are the same (see `oracle.py`).
- No NATTEN, flash-attention, spconv, flex_gemm, utils3d or torchvision; dense and sparse attention go through
  `graft_core.components.attention` (PyTorch SDPA) as in the TRELLIS.2 port.
- The camera is a node input (horizontal field of view of the cropped image, the release's 49.13 degree default); the release
  estimates it on the same crop with MoGe-2 when none is given, which is not part of this port (its code is MIT, but its
  weights are CC BY-NC-SA 4.0, non-commercial). Multi-view cameras are given as azimuths and
  elevations on one orbit instead of a transforms.json.
- Background removal (BiRefNet in the release) is not part of the prompt node: it takes the object's mask.
- The release seeds the global generator once per run; here each stage takes its own seed and skips what the stages before it
  drew, so the same seed on every stage gives the release's noise.
- The 1024 / 1536 cascade's upsampling step and the latent decoders are the TRELLIS.2 stages' (`graft_3d.trellis2`).

Watermark: neither the Pixal3D pipelines nor `inference.py`, `inference_mv.py` and `app.py` apply a watermark to meshes,
renders or textures, so Graft adds none.

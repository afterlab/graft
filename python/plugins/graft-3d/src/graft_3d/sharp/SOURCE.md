# Where this code comes from

Apple Sharp, "Sharp Monocular View Synthesis in Less Than a Second" (Mescheder et al., 2025).

- Code: https://github.com/apple/ml-sharp at aed6527499ef91cba3b54c18d49a870f25947190, Apple sample code licence (LICENSE.md here).
- Weights: https://huggingface.co/apple/Sharp at 50753d96c1f7ad0bae4184ddfb6aa98bca975f29, `sharp_2572gikvuh.pt`
  (2,809,738,232 bytes, sha256 94211a75198c47f61fca7d739ba08a215418d8d398d48fddf023baccc24f073d), Apple Machine Learning Research
  Model License: research only, not for commercial use. Not gated.

## What is adapted, file by file

| Here | From ml-sharp (`src/sharp/`) | Changes |
|---|---|---|
| `network.py` ViT, `SlidingPyramidNetwork` | `models/encoders/vit_encoder.py`, `spn_encoder.py`, `base_encoder.py`, `models/presets/vit.py`; timm's VisionTransformer | the ViT is written out (no timm); attention through `scaled_dot_product_attention`; module names kept, so the release's keys load as they are |
| `network.py` decoders, `MonodepthPredictor`, `GaussianDecoder`, `PredictionHead` | `models/decoders/*.py`, `models/monodepth.py`, `models/gaussian_decoder.py`, `models/heads.py`, `models/blocks.py` | one config (`SharpConfig`) instead of the presets; inference only |
| `network.py` `initialize`, `compose` | `models/initializer.py`, `models/composer.py` | the release's settings only (stride 2, surface_min, colours on all layers; delta factors xy/z 0.001, colour 0.1) |
| `network.py` `predict`, `unprojection`, `to_metres` | `cli/predict.py` (`predict_image`), `utils/gaussians.py` (`unproject_gaussians`, `decompose_covariance_matrices`) | the photo is resized with `torch.nn.functional.interpolate` (bilinear, align_corners, as the release); the rotation of each Gaussian is taken from its covariance with `torch.linalg.eigh` in float64 and turned into a quaternion here (the release uses scipy) |
| `network.py` `srgb_to_linear`, `linear_to_srgb` | `utils/color_space.py` | none |
| `loaders.py` | `models/__init__.py` (`create_predictor`), `cli/predict.py` (`torch.load`) | the checkpoint is read only with `torch.load(weights_only=True)`; the keys are checked against the network; the depth-alignment network and the two ViT classification heads are not built (unused when predicting) |
| `nodes.py` `eye_path`, `look_at` | `utils/camera.py` (`create_eye_trajectory`, `create_camera_matrix`, `compute_max_offset`) | rendered with Graft's rasteriser (`graft_3d.splat.rasterize`) instead of gsplat |
| `nodes.py` `exif_focal_mm`, `focal_px` | `utils/io.py` (`load_rgb`) | none: 35 mm equivalent, else the focal length (times 8.4 below 10 mm), else 30 mm |

Left out: training, the depth-alignment network (`depth_alignment.*` in the checkpoint), the CLI, the gsplat renderer and the
video writer.

## Colours and opacities

Sharp predicts linear colours. The splat value keeps the colour as the release's `save_ply` writes it: sRGB, as the degree 0
spherical harmonic (`(srgb - 0.5) / 0.2820948`), so the PLY Graft saves matches the release's. Opacities are clamped to
1e-6 .. 1 - 1e-6 before their logit is stored.

## Checked against the release

`python/plugins/graft-3d/dev/graft_3d_dev/oracle_sharp.py` is the release's network and prediction code cut down to what the
tests need (generated from the files above; timm's VisionTransformer written out). `python/graft-worker/tests/test_sharp.py`
holds the two equal on tiny random weights: the network's outputs, the Gaussians in metres, the unprojection, and the camera moves.

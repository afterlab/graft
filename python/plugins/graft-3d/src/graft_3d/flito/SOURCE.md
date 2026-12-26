# Where this code comes from

Apple FLiTo, "FLiTo: Fast High-Fidelity 3D Generation via Image Supervision" (Chan, Nezakati et al., ICLR 2027, arXiv 2612.29504): one picture to LiTo's latent
tokens in one mean-flow step; LiTo's decoders turn them into view-dependent 3D Gaussians and into a mesh.

- Code adapted: https://huggingface.co/OzzyGT/flito_custom_blocks at a5b5fa788f1ceeb31d3bcb88c27ad4e6d4e50fe9, the Modular Diffusers
  blocks of FLiTo, Apache-2.0 (Copyright 2026 The HuggingFace Team). Its NOTICE, which applies to the files adapted from it:

  > FLiTo Modular Diffusers blocks. Copyright 2026 The HuggingFace Team. This code is a clean-room reimplementation of the FLiTo
  > inference path described by FLiTo (https://github.com/apple-aiml-research/ml-flito, Apple Inc.). No code was copied from it;
  > the model weights it loads are licensed separately under the Apple Machine Learning Research Model License Agreement. The
  > occupancy decoder reimplements the sparse-structure decoder of TRELLIS (https://github.com/microsoft/TRELLIS, Copyright (c)
  > Microsoft Corporation, MIT License), and the mesh decoder's sparse upsampling follows TRELLIS's subdivide blocks; no TRELLIS
  > code is included. flexicubes_flito.py and flexicubes_tables.py are FlexiCubes (https://github.com/nv-tlabs/FlexiCubes,
  > Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES, Apache License 2.0), in the version TRELLIS uses
  > (https://github.com/MaxtirError/FlexiCubes, commit 815e075), changed as stated at the top of flexicubes_flito.py.

- Reference only (read, nothing copied): Apple's own code, https://github.com/apple-aiml-research/ml-flito at
  8772dd06d13565bfa4b40aa44fa67fe4cfc8a98e (Apple sample code licence), for the demo's picture preparation and the frame.
- Weights: https://huggingface.co/OzzyGT/flito_1step_diffusers at 8c8ad1a573a4ffe0ce035eaeb544d8cb9e66a09b, the diffusers conversion of
  Apple's `flito_1step.ckpt`: 20 files, 5,462,871,040 bytes of weights (declared in `nodes.py` with each file's size and sha256).
  Apple Machine Learning Research Model License: research only, not for commercial use. The image encoder is DINOv2-L with registers
  (Apache-2.0, equal to facebook/dinov2-with-registers-large); the folder carries LICENSE_DINOv2 and LICENSE_TRELLIS (MIT). Not gated.
- Apple's own release, https://huggingface.co/apple/FLiTo at c672b01568d2541820e26509a7b577bf3607c27d, is PyTorch Lightning
  checkpoints (`flito_*.ckpt`, `lito_*.ckpt`): pickles of the training state. Graft does not open them; the registry lists them
  as FLiTo with a sentence that names the folder to use instead, and the loader refuses them the same way.

## What is adapted, file by file

| Here | From flito_custom_blocks | Changes |
|---|---|---|
| `layers.py` | `layers_flito.py`, `transformer_flito.py` (`FLiToRMSNorm`) | attention through Graft's exact attention call; no diffusers `ModelMixin` |
| `transformer.py` | `transformer_flito.py`, diffusers' `TimestepEmbedding` | one config dataclass; the time embedding's stored frequencies are kept in float32 when the rest is bf16, as the file stores them |
| `image.py` | `encoders.py`, `image_adapter_flito.py` | the picture's preparation (centred square crop, OpenCV's INTER_AREA weights) as the port's, in PyTorch; DINOv2 is transformers' `Dinov2WithRegistersModel`, the file's keys renamed to the names the installed transformers uses |
| `voxel.py` | `voxel_decoder_flito.py` | none beyond the config |
| `occupancy.py` | `occupancy_decoder_flito.py` | none beyond the config |
| `gaussians.py` | `gaussian_decoder_flito.py` | the Gaussians turned into Graft's splat frame (below), with their rotations and spherical harmonics; opacity stored as a logit, scales as logs |
| `mesh.py` | `mesh_decoder_flito.py`, `mesh_flito.py` | the grid search for each vertex's 8 nearest Gaussians stops after 3 rings and compares what is left with every Gaussian (the port widens its rings without end, which ran out of memory on a small object); the mesh turned into the splat's frame |
| `flexicubes.py`, `flexicubes_tables.py` | `flexicubes_flito.py`, `flexicubes_tables.py` | copied as they are, NVIDIA's Apache-2.0 header kept; only the import of the tables changed |
| `run.py` | `denoise.py`, `decoders.py` | one picture, one step; noise from Graft's seed |
| `loaders.py`, `nodes.py` | `modular_blocks_flito.py` (the parts of the folder) | Graft's own: each part's config, class name, keys, shapes and stored dtypes are checked before anything loads |

Left out: the pipeline wrappers, the converter from Apple's checkpoints, the 4-step and teacher models, the background remover of the
demo (BRIA RMBG-2.0, non-commercial and gated; Graft's BiRefNet, MIT, is used instead) and the video writer.

## Frame

LiTo's frame has z up and the picture's camera on +x, with +y to the picture's right. Graft's splats and meshes use OpenGL axes with
y up and the picture's camera in front (+z): positions are turned by (x, y, z) -> (y, z, x), each Gaussian's rotation is composed
with the same turn, and each band of spherical harmonics is turned by the rotation that band takes (fitted in float64), so every
Gaussian shows the same colour from the turned directions.

## Checked against the port

`python/plugins/graft-3d/dev/graft_3d_dev/oracle_flito.py` is flito_custom_blocks cut down to the networks and the steps the tests need,
generated by `make_oracle_flito.py` (diffusers' base classes replaced by small stand-ins). `python/graft-worker/tests/test_flito.py`
holds the two equal on tiny random weights in float64 (the picture's preparation, the whole pipeline to Gaussians, and the mesh).
On the real weights in fp32 on a GPU, Graft and the port gave the same Gaussians bit for bit from the same noise.

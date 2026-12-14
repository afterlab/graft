# TRELLIS.2 in graft.mesh3d: sources

| File | Ported from | Licence |
|---|---|---|
| `blocks.py` | TRELLIS.2 `trellis2/modules/{attention,transformer,sparse/attention,sparse/transformer,norm}` | MIT (LICENSE.md) |
| `flow.py` | TRELLIS.2 `trellis2/models/{sparse_structure_flow,structured_latent_flow}.py` | MIT |
| `ss_vae.py` | TRELLIS.2 `trellis2/models/sparse_structure_vae.py` (decoder only; the checkpoint is TRELLIS's `ss_dec_conv3d_16l8_fp16`) | MIT |
| `sampler.py` | TRELLIS.2 `trellis2/pipelines/samplers/{flow_euler,classifier_free_guidance_mixin,guidance_interval_mixin}.py` | MIT |
| `dino.py` | TRELLIS.2 `trellis2/modules/image_feature_extractor.py` (`DinoV3FeatureExtractor`) and the image preparation of `trellis2/pipelines/trellis2_image_to_3d.py`; the encoder itself is transformers' `dinov3_vit` (Apache-2.0) | MIT |
| `configs/pipeline.json` | the sampler parameters and latent normalisation of `microsoft/TRELLIS.2-4B` `pipeline.json` | MIT |

Upstream: github.com/microsoft/TRELLIS.2 at commit 75fbf01; weights microsoft/TRELLIS.2-4B (revision af44b45f2e35a493886929c6d786e563ec68364d) and the
sparse-structure decoder of microsoft/TRELLIS-image-large (revision 25e0d31ffbebe4b5a97464dd851910efc3002d96); DINOv3 ViT-L/16 from the ungated mirror
camenduru/dinov3-vitl16-pretrain-lvd1689m (revision 3c276edd87d6f6e569ff0c4400e086807d0f3881, DINOv3 licence, shown on the declared download).

Changes from upstream:
- The sparse transformer runs each sample of a batch as one dense token sequence through PyTorch SDPA
  (`graft_core.components.attention`), instead of flash-attention / xformers varlen kernels; the computation is the same.
- No `flex_gemm`, `spconv`, `torchsparse`, `flash_attn`, `xformers`, `utils3d` or `easydict` dependencies; training-only
  code (elastic memory, checkpointing, initialisation) is left out.
- Configs come from the tensor shapes (heads from the q/k RMS-norm gains); the sibling `.json` is optional.
- The release seeds the global generator once per run; here each stage takes its own seed (the sparse structure's noise
  equals the release's for the same seed).
- Background removal (BiRefNet / RMBG in the release) is not part of the encoder: the prompt node takes the object's mask.

Watermark: neither the TRELLIS.2 pipeline nor its example scripts apply a watermark to meshes, renders or textures (checked
in `pipelines/`, `example.py`, `app.py`, `o-voxel/`), so Graft adds none.

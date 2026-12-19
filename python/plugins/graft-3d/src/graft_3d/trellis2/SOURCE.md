# TRELLIS.2 in graft.mesh3d: sources

| File | Ported from | Licence |
|---|---|---|
| `blocks.py` | TRELLIS.2 `trellis2/modules/{attention,transformer,sparse/attention,sparse/transformer,norm}` | MIT (LICENSE.md) |
| `flow.py` | TRELLIS.2 `trellis2/models/{sparse_structure_flow,structured_latent_flow}.py` | MIT |
| `ss_vae.py` | TRELLIS.2 `trellis2/models/sparse_structure_vae.py` (decoder only; the checkpoint is TRELLIS's `ss_dec_conv3d_16l8_fp16`) | MIT |
| `sc_vae.py` | TRELLIS.2 `trellis2/models/sc_vaes/{sparse_unet_vae,fdg_vae}.py` (decoders only: ConvNeXt and channel-to-space blocks) | MIT |
| `sparse.py` | TRELLIS.2 `trellis2/modules/sparse/{basic,spatial/spatial2channel}.py`; the submanifold convolution follows FlexGEMM's neighbour-map and weight layout (github.com/JeffreyXiang/FlexGEMM, MIT), written as a PyTorch gather | MIT |
| `ovoxel.py` | o-voxel `o_voxel/convert/flexible_dual_grid.py` (`flexible_dual_grid_to_mesh`, inference path) from the TRELLIS.2 repository | MIT |
| `export.py`, `../mesh/clean.py`, `../mesh/simplify.py` | the steps and defaults of o-voxel `o_voxel/postprocess.py` (`to_glb`, default non-remesh path) from the TRELLIS.2 repository; its CUDA mesh library (cumesh) and nvdiffrast are replaced by PyTorch code written here (clean-up, orientation, hole filling, Garland-Heckbert quadric simplification), xatlas (MIT) for the atlas and `graft_3d.bake` for the texel rasterisation | MIT |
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
- Sparse convolutions gather the 27 neighbours of every cell (a sorted-key lookup instead of FlexGEMM's CUDA hash map)
  and run one matrix product per chunk of cells; the result equals a dense `Conv3d` at the occupied cells. The same
  lookup replaces o-voxel's CUDA hash map in the dual-grid mesh extraction.
- The SC-VAE encoders (mesh to latent, training and the texturing pipeline) are not ported; nor is o-voxel's
  mesh-to-voxel conversion, nor the optional remeshing path of `to_glb`.
- The GLB export's attribute lookup is a trilinear interpolation over the occupied cells (a sorted-key lookup, nearest
  occupied cell within two cells as a fallback) in place of the release's CUDA grid sampler; hole filling closes simple
  boundary loops with a centroid fan.
- Configs come from the tensor shapes (heads from the q/k RMS-norm gains); the sibling `.json` is optional.
- The release seeds the global generator once per run; here each stage takes its own seed and skips what the stages before it
  drew, so the same seed on every stage gives the release's noise.
- Background removal (BiRefNet / RMBG in the release) is not part of the encoder: the prompt node takes the object's mask.

Checked with the release's weights (2026-12-19) on a photo of a fox, against the modules of the commit above: the velocities of the
sparse-structure, shape (512, 1024) and texture (512, 1024) flows differ by 0.2 to 1.2 % (bf16 rounding), the same on every part of the
object; the official sampler and networks on the same noise give the same cells (1462 of 1463) and the same picture; both SC-VAE
decoders give the same 209360 cells with values within 3e-6 (float32, the end of the tail).

Watermark: neither the TRELLIS.2 pipeline nor its example scripts apply a watermark to meshes, renders or textures (checked
in `pipelines/`, `example.py`, `app.py`, `o-voxel/`), so Graft adds none.

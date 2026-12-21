# Direct3D-V3 in graft.mesh3d: sources

Code and weights checked before the port: DreamTechAI/Direct3D-V3 (GitHub, commit 9429fd8d11ceaea421c8d80f233a675115764431) is MIT (`LICENSE`,
copied in [LICENSE.md](LICENSE.md)); its README leaves outside weights under their own licences. The single files
Comfy-Org/Direct3D-v3 (Hugging Face, revision 87eb28efa85057d6b2b4843b2641b22df8ede363) are the release's stages repackaged, MIT; the image encoder there,
`clip_vision/dino_v3_vit_h_bf16.safetensors` (DINOv3 ViT-H+/16), carries Meta's DINOv3 License.

| File | Ported from | Licence |
|---|---|---|
| `dit.py` | `direct3d/models/sparse_dit.py` (the sparse DiT, its U-ViT skips, rotary embedding and q/k norm) and `sparse_atten.py` (plain and shifted windows) | MIT |
| `decoder.py` | `direct3d/models/decoder.py` (the pixel-attention decoder of each 8^3 patch) | MIT |
| `encoder.py` | `direct3d/models/image_encoder.py` and `direct3d/utils/image.py` (crop, grey composite, BGR, white square, the four DINOv3 layers); DINOv3 itself is transformers' `dinov3_vit` (Apache-2.0), configured as in `graft_3d.pixal3d.encoder` | MIT |
| `sampler.py` | `direct3d/schedulers/x0_prediction_sampler.py` | MIT |
| `voxelize.py` | `direct3d/utils/voxelization.py` and the rule of `third_party/voxelization/src/voxel_kernel.cu` (triangle-box overlap, patch dilation) | MIT |
| `sparse_mc.py` | `direct3d/utils/sparse_mc.py` | MIT |
| `fill.py` | `direct3d/utils/fill_holes.py` and the rule of `third_party/fill_holes/src/fillhole_kernel.cu` (boundary loops, ear clipping by angle) | MIT |
| `loaders.py`, `nodes.py` | `direct3d/pipeline.py` (stage settings, the 512 / 1024 / 1536 cascade, `max_tokens`) and `direct3d/utils/mesh.py` (simplification to `target_faces`) | MIT |
| plugin `dev/graft_3d_dev/oracle_direct3d.py` (dev only) | `sparse_atten.py`, `decoder.py` and `sparse_dit.py` in one file, flash-attention replaced by a plain softmax, for the tests | MIT |

Changes from upstream:
- No flash-attention: window attention is one PyTorch SDPA call per window.
- No CUDA extensions: voxelisation and hole filling are written in torch and NumPy after the kernels' rules (the tests check a
  cube, a thin sheet and a plane on a voxel face against a brute-force copy of the rule).
- Marching cubes use Graft's own case table (`graft_3d.hunyuan3d.mcubes`) instead of scikit-image's; simplification is Graft's
  own (`graft_3d.mesh.simplify`) instead of pyfqmr.
- Background removal (BiRefNet in the release) is not part of the refine node: it takes the object's mask.
- The coarse mesh comes from any node (the template uses TRELLIS.2; the release uses VecShape, which is not part of this port).
- The noise of each stage comes from a CPU generator seeded by the node, so a seed draws the same noise on every machine.
- The pass without the picture is skipped outside the guidance interval, where its weight is zero.
- One guidance interval for all stages (the release's defaults are the same for every stage); steps and CFG are per stage.

Watermark: neither `infer.py`, `app.py` nor the pipeline marks the meshes, so Graft adds none.

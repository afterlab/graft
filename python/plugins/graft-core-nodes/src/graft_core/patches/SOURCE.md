# Provenance of the patch code

| File | Upstream | Licence |
|---|---|---|
| `fun_union.py` | aigc-apps/VideoX-Fun `videox_fun/models/z_image_transformer2d_control.py`, `qwenimage_transformer2d_control.py`, `qwenimage21_transformer2d_control.py`, `flux2_transformer2d_control.py`, `minimax_h3_transformer3d_control.py` and the matching control pipelines | Apache-2.0 (`graft_core/configs/LICENSE-Apache-2.0.txt`) |
| `lllite.py` | kohya-ss/sd-scripts `networks/control_net_lllite_anima.py` | Apache-2.0 (`graft_core/configs/LICENSE-Apache-2.0.txt`) |

Both are rewrites, not copies. The Fun ControlNet Union control blocks are the family networks' own block classes,
run through the network's block call at its declared patch points; only the control embedder, `before_proj` /
`after_proj` and the layer placement follow the reference. The LLLite conditioning trunk and per-linear modules follow
the reference's v2 layout (FiLM, depth embeddings, optional ASPP) and hook the live network's linears. Only the control
modes are implemented (no inpainting). No weights are vendored.

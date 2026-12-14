# Hunyuan3D 2.1 shape: provenance

Clean-room implementation. No Tencent code was opened, read or copied (the Tencent Hunyuan community licence covers the
release's inference code). The modules here were written from:

- the Hunyuan3D 2.0 and 2.1 technical reports (arXiv 2501.12202, 2506.15442): vecset ShapeVAE with point-query
  cross-attention encoder and an SDF/occupancy decoder, flow-matching DiT with image cross-attention, mixture-of-experts
  layers and long skips, DINOv2 image conditioning, marching cubes extraction;
- the release's published model configs (hyperparameters only: widths, depths, heads, 4096 latent tokens, top-2
  experts, the latent scale factor 1.0039506158752403, 8 Fourier frequencies, image size 518, border ratio 0.15);
- the checkpoint layout: tensor names and shapes of the single-file safetensors repack and the module names stored in the
  release's `.ckpt` (read from the pickle's opcode stream without unpickling).

Permissive references for conventions the layout shows: the shap-e transformer layout (openai/shap-e, MIT: `c_qkv`,
`c_proj`, `c_fc`, `ln_1`/`ln_2`, per-head split of fused projections); DINOv2 runs on transformers' `Dinov2Model`
(Apache-2.0). The marching-cubes case table is derived in code (mcubes.py), not copied.

## Conventions the layout leaves open

Defaults in `config.Conventions`; `python -m graft_3d.hunyuan3d.probe <file>` scores each alternative on real weights
(VAE: reconstruction IoU of an analytic torus; DiT: velocity error on the noised torus latent).

| Choice | Default | Alternative |
|---|---|---|
| skip fusion input | `cat([skip, x])` | `cat([x, skip])` |
| block norms | norm1 self-attn, norm2 cross-attn, norm3 feed-forward (module order) | norm2 and norm3 swapped |
| time input | t in [0, 1] (0 = noise), sinusoid [sin, cos], width = hidden, one token in front | t x 1000; [cos, sin]; 1 = noise |
| expert weights | softmax top-2, not renormalised, plus the shared expert | renormalised |
| VAE fused projections | split per head (shap-e) | split as whole q/k/v blocks |
| Fourier features | `[x, sin(x f), cos(x f)]`, coordinate-major, f = 2^0..2^7 | frequency-major |
| negative prompt | all-zero DINOv2 tokens | |
| activations | DiT MLP GELU (tanh), experts and time MLP GELU, VAE MLP GELU | |

## Weights

The weights (tencent/Hunyuan3D-2.1) carry the Tencent Hunyuan 3D 2.1 Community License, which excludes use in the
European Union, the United Kingdom and South Korea and has its own use conditions; users bring the weights, and the
declared download shows the licence. The upstream shape pipeline applies no watermark, so Graft adds none.

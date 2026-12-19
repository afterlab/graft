# Hunyuan3D 2.1 shape and paint: provenance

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

Measured on the 2.1 weights (2026-12-19): the VAE rebuilds the torus with an IoU of 0.996 (the other readings 0.26 or less);
the DiT's error is 0.833 with the defaults and higher with every alternative (last column). Two things came out of that run:

- The DiT's `to_q`, `to_k` and `to_v` are not what their names say. Read by name the model gave no surface at all. The norms of
  the weight rows, taken per head, repeat with the period of one fused projection split per head (q, k, v of head 0, then of
  head 1, ...), cut in three equal parts; cross-attention fuses k and v the same way. That is the layout the VAE (and shap-e)
  uses.
- The latent the DiT is scored on has to be a sample of the VAE's posterior (std 1.0). Its mean (std 0.5) is nothing the DiT
  was trained on, and every reading scores badly with it.

| Choice | Default | Alternative (error) |
|---|---|---|
| DiT attention projections | `to_q`/`to_k`/`to_v` are thirds of one projection split per head; cross-attention: `to_k`/`to_v` are halves | as named (1.152) |
| skip fusion input | `cat([skip, x])` | `cat([x, skip])` (1.060) |
| block norms | norm1 self-attn, norm2 cross-attn, norm3 feed-forward (module order) | norm2 and norm3 swapped (0.885) |
| time input | t in [0, 1] (0 = noise), sinusoid [sin, cos], width = hidden, one token in front | t x 1000 (0.930); [cos, sin] (1.140); 1 = noise (0.944) |
| expert weights | softmax top-2, not renormalised, plus the shared expert | renormalised (0.843) |
| VAE fused projections | split per head (shap-e) | split as whole q/k/v blocks |
| Fourier features | `[x, sin(x f), cos(x f)]`, coordinate-major, f = 2^0..2^7 | frequency-major |
| negative prompt | all-zero DINOv2 tokens | |
| activations | DiT MLP GELU (tanh), experts and time MLP GELU, VAE MLP GELU | |

## Weights

The weights (tencent/Hunyuan3D-2.1) carry the Tencent Hunyuan 3D 2.1 Community License, which excludes use in the
European Union, the United Kingdom and South Korea and has its own use conditions; users bring the weights, and the
declared download shows the licence. The upstream shape pipeline applies no watermark, so Graft adds none.

## Paint (`paint/`)

Clean-room as well: no Tencent code was opened (the release's paint folder ships `unet/model.py`, `modules.py` and
`attn_processor.py` under the Tencent licence; they were not downloaded or read). Written from:

- the Hunyuan3D 2.0 and 2.1 reports and the MaterialMVP report (arXiv 2503.10289): a multi-view UNet built on SD 2.1
  (zero-terminal-SNR, v-prediction) conditioned on normal and position maps of the views, a reference branch (a second UNet
  run on the reference image whose features the views attend to), multi-view attention added in parallel with the
  self-attention, 3-D-aware rotary positions in the multi-view attention, DINOv2 image features, and two material channels
  (albedo, metallic-roughness) sharing the network with their own self-attention projections and aligned reference
  attention;
- the folder's published configs (`model_index.json`, `unet/config.json`, `vae/config.json`, `scheduler/scheduler_config.json`):
  the SD 2.x layer plan, DDIM v-prediction, trailing timesteps, zero-SNR rescale;
- the checkpoint layout: tensor names and shapes of `unet/diffusion_pytorch_model.bin` (read from its pickle with a
  restricted unpickler that builds no objects but name/shape records): `unet.*` (12 input channels), `unet_dual.*` (4),
  `learned_text_clip_{albedo,mr,ref}` [77, 1024], `image_proj_model_dino` (1536 -> 4 x 1024 + LayerNorm), per block
  `transformer.*` (the SD block), `attn_multiview`, `attn_refview` (+ `processor.to_{v,out}_mr`), `attn_dino`, and
  `transformer.attn1.processor.to_{q,k,v,out}_mr`.

Permissive code used: diffusers' `UNet2DConditionModel` and `AutoencoderKL` (Apache-2.0) for the SD 2.x layers;
transformers' `Dinov2Model` (Apache-2.0); the zero-SNR rescale and DDIM step follow the paper formulas. The 1536-wide
DINOv2 is ViT-g/14 (facebook/dinov2-giant, Apache-2.0), a separate download.

### Paint conventions the layout leaves open

Defaults in `paint.config.Conventions`; `python -m graft_3d.hunyuan3d.paint.probe <paint folder> <dino folder> --mesh M.obj
--texture T.png` measures the albedo branch's velocity error on a textured mesh for each alternative (one at a time).

Measured on the 2.1 weights (2026-12-19) with the public "Spot" cow mesh: 0.130 with the defaults, 1.829 for a prediction of
zero. The alternatives' errors are in brackets; a difference under 5 % on one mesh is chance, so the near ties (geometry
background, 4 or 8 cells, DINOv2 size) were settled on two more textured meshes as well. The candidates for the axes, the channel split
and the grid are guesses from how such pipelines are commonly built, not from Tencent's code; they stand because the weights
score them best. The metallic-roughness packing shows in the painted views: metal parts come out red with the rest of the
channel at zero, and the error against known maps halves (0.31 instead of 0.62).

How the two materials read the reference decides the colours. Read apart (each material's value projection split into heads by
itself), the reference image hardly changed the result and a red robot came out orange. The weights show the right reading: the
change training made to an output projection lies along the features it was trained on, and for `to_out` and `to_out_mr` that
holds only when `to_v` and `to_v_mr` are joined to one vector first, split into heads, and each head then halved between the
materials. With it the velocity error of the front view falls from 0.39 to 0.25, 0.30 to 0.21 and 0.42 to 0.31 on three textured
meshes, and the painted red, cream and leather match the photos.

| Choice | Default | Alternatives (error) |
|---|---|---|
| geometry latents after the noisy latent | normal, position | position, normal (0.138) |
| normal map frame | world | camera (0.135) |
| axes of normals and positions | z up: (x, -z, y) of the y-up mesh | y up (0.138) |
| geometry background | mid grey, as behind the painted views | white (0.133), black (0.140) |
| orthographic half-height over the mesh in [-1, 1]^3 | 1.1 | 1.0, 1.2 (errors at another zoom do not compare) |
| multi-view rotary positions | 3-D: 24/24/16 of a 64-wide head for x/y/z, neighbouring channels paired, theta 10000 | none (0.165) |
| rotary grid | 8 cells per token and axis; a token sits at the mean position of the object pixels it covers | 1 (0.169), 2 (0.143), 4 (0.127), 16 (0.139) |
| metallic-roughness packing | red metallic, green roughness, blue empty; the node puts it into glTF packing | glTF packing |
| reference feature | the block's normalised self-attention input | the hidden state before the norm (1.758) |
| reference values of the two materials | joined, split into heads, each head halved between them | each split into heads by itself (0.139) |
| metallic-roughness reference attention | albedo's attention weights, its own values | its own queries (no effect on the albedo error the probe measures) |
| DINOv2 tokens | all (class token first), 224 px, after the final norm | class token only (0.244); 518 px (0.129) |
| reference UNet timestep | 0 | |
| CFG negative | reference latent and DINOv2 features zeroed | reference and image attentions left out (not scored: the probe runs without guidance) |
| view set | front, right, back, left, top, bottom | any azimuth:elevation list |
| reference image | the object on white with a 0.1 border at the view size | |
| sampler defaults | 30 steps, CFG 3 (the template and the example use 2, which is closer to the photo's colours) | |

The paint model applies no watermark; Graft adds none.

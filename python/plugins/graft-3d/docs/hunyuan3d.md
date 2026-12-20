# Hunyuan3D 2.1 (shape and paint)

Image to 3D mesh: Tencent's Hunyuan3D 2.1 shape model. One image of an object goes in; a closed triangle mesh comes out
(y-up, inside [-1.01, 1.01]^3). Texturing is the second stage, Hunyuan3D paint (below): PBR textures (base colour,
metallic-roughness) painted from the same image.

The template **Hunyuan3D 2.1 photo to textured 3D model** (`assets/templates/hunyuan3d-image-to-3d.graft`) does both from an
ordinary photo: BiRefNet cuts the object out, then shape, paint, upscale and bake.

## Licence

All weights of Hunyuan3D 2.1 are under the **Tencent Hunyuan 3D 2.1 Community License**. Read it before you use the model:

- It does not apply in the European Union, the United Kingdom and South Korea: there is no licence to use the model there.
- If your products had more than 1 million monthly active users, you have to ask Tencent for a licence.
- The model and its output may not be used to improve any other AI model.

DINOv2 is Apache-2.0 and Real-ESRGAN is BSD-3-Clause. The upstream pipeline adds no watermark and neither does Graft.

## Files

| File | Size | Notes |
|---|---|---|
| `hunyuan_3d_v2.1.safetensors` (declared download `hunyuan3d-2.1-shape`) | 7.37 GB | DiT, ShapeVAE and DINOv2 conditioner in one file (fp16) |
| the release's `hunyuan3d-dit-v2-1/model.fp16.ckpt` | 7.37 GB | same tensors, pickled; read with torch's weights-only loader |

Put the file in `mesh_models/` of a model folder; it is detected as kind `mesh_model`, architecture `hunyuan3d`. The
safetensors file is known in any model folder by its tensors, the `.ckpt` only in `mesh_models/`, by its name or its
folder's (it is never opened to find out).

## Nodes

- **Load Hunyuan3D 2.1** (`LoadHunyuan3D`): the file -> `model` (DiT), `vae` (ShapeVAE), `encoder` (DINOv2). fp16 on a GPU, fp32 on a CPU.
- **Hunyuan3D encode image** (`Hunyuan3DEncodeImage`): image + mask -> DINOv2 tokens. The object is cropped, centred on
  white with a 0.15 border and resized to 518 px. Give it a mask (background removal, or a PNG's transparency; both with
  `mask_is = object`).
- **Hunyuan3D shape latent** (`Hunyuan3DShapeLatent`): 50 flow steps, CFG 5 by default; 4096 tokens x 64 channels.
- **Hunyuan3D decode shape** (`Hunyuan3DDecodeShape`): the ShapeVAE field on a 256^3 grid (384 or 512 for detail),
  marching cubes at level 0 -> `Mesh`, plus vertex and face counts. Save it with **Save mesh** (GLB or OBJ).

Example: `examples/hunyuan3d-shape.graft` (image -> GLB with a poster).

## Defaults and limits

- One image per run (a batch is refused; map over a list for several).
- VRAM: the DiT is 3.3 B parameters (6.6 GB in fp16); the three networks load one at a time. Decoding cost grows with
  the cube of `resolution`; `chunk` trades speed for memory.
- With a VRAM budget of 12 GB the shape example gives the same mesh as without one.
- Fur comes out ragged, and a thin tail can end in a hollow stub. Solid objects come out closed and clean.
- The mesh is the raw marching-cubes surface (668,544 faces in the example at 256). **Clean up mesh** after decode shape removes loose
  parts and simplifies it to a face count you set; do that before the paint stage, because it takes meshes without textures.
- The DiT and VAE are a clean-room implementation; the conventions the weight layout leaves open are listed in
  `src/graft_3d/hunyuan3d/SOURCE.md` and checked on real weights with `python -m graft_3d.hunyuan3d.probe <file>`.

## Paint (PBR textures)

### Files

| Files | Size | Notes |
|---|---|---|
| the release folder `hunyuan3d-paintpbr-v2-1/` (declared download `hunyuan3d-paintpbr-v2-1`, tencent/Hunyuan3D-2.1) | 4.3 GB | `model_index.json`, `unet/` (`config.json`, `diffusion_pytorch_model.bin`: multi-view UNet + reference UNet, fp16), `vae/` (`config.json`, `diffusion_pytorch_model.bin`), `scheduler/`. The download has only these files. In a copy of your own, `text_encoder/`, `image_encoder/`, `tokenizer/` and the `.py` files are not read |
| DINOv2 ViT-g/14 folder (declared download `dinov2-giant`, facebook/dinov2-giant, Apache-2.0) | 4.5 GB | `config.json`, `model.safetensors` |
| a Real-ESRGAN x4 model (declared download `realesrgan-x4plus`, `upscale_models/`) | 67 MB | upscales the painted views before the bake; without it, bake the painted views as they are |

Put both folders in a model folder (`mesh_models/` works): the paint folder is detected as kind `mesh_model`,
architecture `hunyuan3d_paint`; the DINOv2 folder as `image_encoder`, `dinov2`.

### Nodes

- **Load Hunyuan3D 2.1 paint** (`LoadHunyuan3DPaint`): the paint folder and the DINOv2 folder -> `paint` (both UNets),
  `vae`, `encoder` (DINOv2 ViT-g; the shape model's DINOv2-L does not fit).
- **Hunyuan3D paint views** (`Hunyuan3DPaintViews`): a mesh -> orthographic views around it (fitted to [-1, 1]^3) with its
  normal and position maps. Default views: front, right, back, left, top, bottom (`azimuth:elevation` pairs, editable);
  `front` names the mesh axis the object faces (`+z` for the shape model's meshes), so view 0 matches the image prompt.
- **Hunyuan3D paint** (`Hunyuan3DPaint`): image (+ mask) and the views -> albedo and metallic-roughness views (glTF
  packing: G roughness, B metallic). 30 DDIM steps (v-prediction, zero-terminal-SNR schedule), CFG 3 on the image prompt;
  the example and the template use 2, which keeps the photo's colours (3 and above make them more saturated and darker).
  The image is cropped to the object and centred on white, as for the shape model.
- **Hunyuan3D bake texture** (`Hunyuan3DBakeTexture`): the mesh, its views and the painted (optionally upscaled) views ->
  the mesh with a UV atlas (xatlas), a base-colour texture and a metallic-roughness texture (2048 px by default), unseen
  texels filled and seams padded, plus the fraction of texels a view saw. Save it with **Save mesh** as GLB.

Example: `examples/hunyuan3d-paint.graft` (image -> shape -> paint -> Real-ESRGAN x4 -> bake -> PBR GLB with a poster).

### Defaults and limits

- VRAM: the two UNets (about 2 B parameters together, fp16), the VAE and DINOv2 load one at a time; six views and two
  materials run as one batch of 12 per pass (two passes per step with CFG).
- The example and the template clean the mesh up to 100,000 faces before the paint. A raw mesh works too, but unwraps much more slowly.
- No texture inpainting model: texels no view sees (the inside of a leg, deep concavities) take the colours of the surface they are
  part of, without any pattern.
- Clean-room implementation from the reports and the weight layout; the conventions the layout leaves open are listed in
  `src/graft_3d/hunyuan3d/SOURCE.md` and checked on real weights with `python -m graft_3d.hunyuan3d.paint.probe`.

## Measured for 0.1.0

The release files in fp16. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [Hunyuan3D 2.1 photo to textured 3D model](../../assets/templates/hunyuan3d-image-to-3d.graft) | GLB | 62 s (26 s) | 16.3 GB | 62 s, 8.0 GB |
| [Hunyuan3D 2.1 image to mesh](../../python/plugins/graft-3d/examples/hunyuan3d-shape.graft) | GLB | 22 s (15 s) | 8.8 GB | – |
| [Hunyuan3D 2.1 image to textured mesh](../../python/plugins/graft-3d/examples/hunyuan3d-paint.graft) | GLB | 44 s (26 s) | 15.9 GB | – |

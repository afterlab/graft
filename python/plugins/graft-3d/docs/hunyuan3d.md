# Hunyuan3D 2.1 (shape)

Image to 3D mesh: Tencent's Hunyuan3D 2.1 shape model. One image of an object goes in; a closed triangle mesh comes out
(y-up, inside [-1.01, 1.01]^3). Texturing (Hunyuan3D paint) is a separate stage.

## Files

| File | Size | Notes |
|---|---|---|
| `hunyuan_3d_v2.1.safetensors` (declared download `hunyuan3d-2.1-shape`) | 7.37 GB | DiT, ShapeVAE and DINOv2 conditioner in one file (fp16) |
| the release's `hunyuan3d-dit-v2-1/model.fp16.ckpt` | 7.37 GB | same tensors, pickled; read with torch's weights-only loader |

Put the file in any model folder (`mesh_models/` is the usual one); it is detected as kind `mesh_model`, architecture
`hunyuan3d`. Licence: Tencent Hunyuan 3D 2.1 Community License (not for use in the EU, the UK or South Korea; see the
licence). The upstream pipeline adds no watermark and neither does Graft.

## Nodes

- **Load Hunyuan3D 2.1** (`LoadHunyuan3D`): the file -> `model` (DiT), `vae` (ShapeVAE), `encoder` (DINOv2). fp16 on a GPU, fp32 on a CPU.
- **Hunyuan3D encode image** (`Hunyuan3DEncodeImage`): image + mask -> DINOv2 tokens. The object is cropped, centred on
  white with a 0.15 border and resized to 518 px. Give it a mask (background removal, or a PNG's transparency with
  `mask_is = background`).
- **Hunyuan3D shape latent** (`Hunyuan3DShapeLatent`): 50 flow steps, CFG 5 by default; 4096 tokens x 64 channels.
- **Hunyuan3D decode shape** (`Hunyuan3DDecodeShape`): the ShapeVAE field on a 256^3 grid (384 or 512 for detail),
  marching cubes at level 0 -> `Mesh`, plus vertex and face counts. Save it with **Save mesh** (GLB or OBJ).

Example: `examples/hunyuan3d-shape.graft` (image -> GLB with a poster).

## Defaults and limits

- One image per run (a batch is refused; map over a list for several).
- VRAM: the DiT is 3.3 B parameters (6.6 GB in fp16); the three networks load one at a time. Decoding cost grows with
  the cube of `resolution`; `chunk` trades speed for memory.
- No mesh simplification or floater removal: the mesh is the raw marching-cubes surface (about 0.3-1 M faces at 256).
- The DiT and VAE are a clean-room implementation; the conventions the weight layout leaves open are listed in
  `src/graft_3d/hunyuan3d/SOURCE.md` and checked on real weights with `python -m graft_3d.hunyuan3d.probe <file>`.

# Hunyuan3D paint

Paint the views of a mesh from an image prompt with the Hunyuan3D 2.1 multi-view PBR model: albedo and metallic-roughness (glTF packing: G roughness, B metallic) per view, in the views' order. With a mask the object is cropped and centred on white, as for the shape model; without one the whole image is the object.

## Inputs

- **paint** (`Model<hunyuan3d_paint>`)
- **vae** (`Model<hunyuan3d_paint_vae>`)
- **encoder** (`Model<dinov2>`)
- **views** (`Opaque<graft.mesh3d.hunyuan3d_paint_views>`)
- **image** (`Image`)
- **mask** (`Mask`, optional): The object's alpha, or its inverse (see mask_is).
- **mask_is** (`String`, default object): object: 1 = object (background-removal output). background: 1 = background, as Load image's mask from a PNG's transparency.
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **steps** (`Int`, default 30)
- **CFG** (`Float`, default 3.0): Classifier-free guidance on the image prompt (1 = one pass per step).

## Outputs

- **albedo** (`Image`)
- **metallic_roughness** (`Image`)

Node type `graft.mesh3d@1.0/Hunyuan3DPaint`, category `3d/hunyuan3d`.

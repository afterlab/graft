# Hunyuan3D bake texture

Bake painted views into UV textures on the mesh they were rendered from: xatlas unwrap, depth-tested back-projection of every view (views facing the surface weigh more), unseen texels filled from the surface around them, seams padded. Put Clean up mesh before the views and this node: a generated mesh of 100 000 faces unwraps in seconds and into far fewer charts than the raw one. The views may be upscaled first. The result carries a base-colour texture and, when given, a metallic-roughness texture (glTF PBR).

## Inputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **views** (`Opaque<graft.mesh3d.hunyuan3d_paint_views>`)
- **albedo** (`Image`)
- **metallic_roughness** (`Image`, optional)
- **texture_size** (`Int`, default 2048)
- **front_weight** (`Float`, default 1.0, advanced): Extra weight of the first (front) view, which follows the image prompt most closely.

## Outputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **coverage** (`Float`)

Node type `graft.mesh3d@1.0/Hunyuan3DBakeTexture`, category `3d/hunyuan3d`.

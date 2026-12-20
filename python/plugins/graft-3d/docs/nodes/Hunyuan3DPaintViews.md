# Hunyuan3D paint views

Render the views the paint model textures: orthographic cameras around the mesh (fitted to [-1, 1]^3), with its normal and position maps. Views are azimuth:elevation pairs in degrees; azimuth 0 looks at the side named by front (the side the image prompt shows). The default is front, right, back, left, top and bottom.

## Inputs

- **mesh** (`Opaque<graft.mesh3d.mesh>`)
- **views** (`String`, default 0:0, 90:0, 180:0, 270:0, 0:90, 180:-90): azimuth:elevation pairs in degrees, comma separated.
- **front** (`String`, default +z): The mesh axis the object faces (y is up).
- **resolution** (`Int`, default 512): Pixels per view (512 is the model's size).

## Outputs

- **views** (`Opaque<graft.mesh3d.hunyuan3d_paint_views>`)
- **normals** (`Image`)
- **positions** (`Image`)

Node type `graft.mesh3d@1.0/Hunyuan3DPaintViews`, category `3d/hunyuan3d`.

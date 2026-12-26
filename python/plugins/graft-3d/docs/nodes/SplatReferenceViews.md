# Splat reference views

From the first video of solved or trained cameras: the frames nearest the front, right, back and left, the face of a clean picture cut where the front frame's head is, a grid of six head crops (front, front-right, right, back, left, front-left) and a sheet of the picture with the right, back and left frames, on neutral grey.

## Inputs

- **cameras** (`Opaque<graft.core.cameras>`)
- **frames** (`Image`)
- **mattes** (`Mask`)
- **picture** (`Image`): The clean opening picture (background removed): the sharpest front and face.
- **head_size** (`Float`, default 0.34): The head's share of the matte's height.

## Outputs

- **front** (`Image`)
- **right** (`Image`)
- **back** (`Image`)
- **left** (`Image`)
- **face_front** (`Image`)
- **face_grid** (`Image`)
- **body_sheet** (`Image`)

Node type `graft.mesh3d@1.0/SplatReferenceViews`, category `3d/splat`.

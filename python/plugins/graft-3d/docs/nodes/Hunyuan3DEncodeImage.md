# Hunyuan3D encode image

The image prompt of Hunyuan3D 2.1: DINOv2 tokens of the object. With a mask the object is cropped, centred on white with a border and resized, as the release prepares it; without one the whole image is the object, so remove the background first (a background-removal node gives the mask).

## Inputs

- **encoder** (`Model<dinov2>`)
- **image** (`Image`)
- **mask** (`Mask`, optional): The object's alpha, or its inverse (see mask_is).
- **mask_is** (`String`, default object): object: 1 = object (background-removal output). background: 1 = background, as Load image's mask from a PNG's transparency.
- **border_ratio** (`Float`, default 0.15, advanced): Empty margin around the object, as a fraction of the square input.

## Outputs

- **conditioning** (`Opaque<graft.mesh3d.hunyuan3d_cond>`)

Node type `graft.mesh3d@1.0/Hunyuan3DEncodeImage`, category `3d/hunyuan3d`.

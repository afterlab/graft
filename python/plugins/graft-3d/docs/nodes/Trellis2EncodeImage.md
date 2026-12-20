# TRELLIS.2 encode image

The image prompt of TRELLIS.2: DINOv3 tokens of the object. With a mask (alpha, 1 = object) the image is cropped to the object, square, and premultiplied, as the release does; without one it is used whole, so remove the background first (a background-removal node gives the mask). 512 px feeds the 512 stages, 1024 the 1024 ones.

## Inputs

- **encoder** (`Model<dinov3>`)
- **image** (`Image`)
- **mask** (`Mask`, optional): The object's alpha, or its inverse (see mask_is).
- **mask_is** (`String`, default object): object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. background: 1 = background.
- **resolution** (`Int`, default 512): 512 for the 512 stages, 1024 for the 1024 ones.
- **crop** (`Bool`, default true, advanced): Crop to the mask's bounding box (alpha > 0.8).

## Outputs

- **conditioning** (`Opaque<graft.mesh3d.trellis2_cond>`)

Node type `graft.mesh3d@1.0/Trellis2EncodeImage`, category `3d/trellis2`.

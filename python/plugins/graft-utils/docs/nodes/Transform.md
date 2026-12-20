# Transform

Scale about the image size (Lanczos), rotate around the centre (bicubic, same canvas) and translate on a same-size black canvas, in that order.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): Transformed with the image and returned as the mask output.
- **angle** (`Float`, default 0.0)
- **scale** (`Float`, default 1.0)
- **translate x** (`Int`, default 0): Shift to the right in pixels.
- **translate y** (`Int`, default 0): Shift down in pixels.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.utils@1.0/Transform`, category `image/transform`.

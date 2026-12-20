# Move image

Move the image by (x_offset, y_offset) pixels on a same-size black canvas; what moves off the edge is cut.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): Transformed with the image and returned as the mask output.
- **x offset** (`Int`, default 0): Shift to the right in pixels.
- **y offset** (`Int`, default 0): Shift down in pixels.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.utils@1.0/Translate`, category `image/transform`.

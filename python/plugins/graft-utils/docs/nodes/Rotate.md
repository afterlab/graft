# Rotate

Rotate counter-clockwise by an angle in degrees around the centre. The corners are filled black; expand grows the canvas so nothing is cut off.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): Transformed with the image and returned as the mask output.
- **angle** (`Float`, default 0.0)
- **expand** (`Bool`, default false)
- **resample** (`String`, default bilinear)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.utils@1.0/Rotate`, category `image/transform`.

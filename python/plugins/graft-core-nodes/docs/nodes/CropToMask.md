# Crop to mask

Cut the part of the image around a mask (its bounding box plus padding, widened to a square where the image allows) and resize it so its long side is the target side, each side a multiple of `multiple_of`. Returns the crop, the mask cut the same way and the crop region for StitchCrops. An empty mask is an error.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`)
- **padding** (`Int`, default 32)
- **target_side** (`Int`, default 1024): Long side of the crop in pixels; 0 keeps the cut size.
- **multiple_of** (`Int`, default 8, advanced)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)
- **crop** (`Opaque<graft.core.crop>`)

Node type `graft.core@1.0/CropToMask`, category `detail/crop-stitch`.

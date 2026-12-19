# Sharpen

A fixed sharpen kernel, or an unsharp mask with radius, percent and threshold.

## Inputs

- **image** (`Image`)
- **method** (`String`, default sharpen)
- **radius** (`Float`, default 2.0): In pixels (unsharp_mask).
- **percent** (`Int`, default 150)
- **threshold** (`Int`, default 3): Smallest difference that is sharpened, in levels of 0 to 255 (unsharp_mask).

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/Sharpen`, category `image/effects`.

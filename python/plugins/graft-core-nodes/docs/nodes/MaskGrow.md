# Grow mask

Grow a mask by a number of pixels, or shrink it with a negative number. Tapered rounds the corners (an octagonal footprint); otherwise the footprint is a square.

## Inputs

- **mask** (`Mask`)
- **pixels** (`Int`, default 8)
- **tapered** (`Bool`, default true)

## Outputs

- **mask** (`Mask`)

Node type `graft.core@1.0/MaskGrow`, category `mask`.

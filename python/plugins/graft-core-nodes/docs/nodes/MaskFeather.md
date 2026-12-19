# Feather mask

Soften the edge of a mask with a Gaussian blur; the radius is in pixels (sigma = radius / 2).

## Inputs

- **mask** (`Mask`)
- **radius** (`Int`, default 8): Width of the soft edge in pixels.

## Outputs

- **mask** (`Mask`)

Node type `graft.core@1.0/MaskFeather`, category `mask`.

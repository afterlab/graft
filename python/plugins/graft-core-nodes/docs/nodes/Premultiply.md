# Premultiply alpha

Multiply the colour by the alpha mask. Images in Graft are straight (not premultiplied) by default; use this before an operation that expects premultiplied colour.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`): Alpha: 1 = opaque.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/Premultiply`, category `image/blend`.

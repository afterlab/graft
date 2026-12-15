# Unpremultiply alpha

Divide the colour by the alpha mask where alpha is above zero (the inverse of Premultiply).

## Inputs

- **image** (`Image`)
- **mask** (`Mask`): Alpha: 1 = opaque.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/Unpremultiply`, category `image/blend`.

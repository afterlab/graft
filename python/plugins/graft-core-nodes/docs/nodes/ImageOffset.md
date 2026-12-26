# Offset image

Move a picture sideways and down; what leaves at one edge comes back at the other. At 50 % the edges meet in the middle, where a seam of a texture that should tile is easy to see.

## Inputs

- **image** (`Image`)
- **Right (%)** (`Float`, default 50.0): Per cent of the width; below 0 moves left.
- **Down (%)** (`Float`, default 50.0): Per cent of the height; below 0 moves up.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/ImageOffset`, category `image/transform`.

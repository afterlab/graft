# Keystone

Straighten converging lines in a photo. `vertical` above 0 stretches the top (a building shot looking up, whose top leans in); below 0 stretches the bottom. `horizontal` above 0 stretches the right edge likewise; below 0 the left edge. The size is kept; the picture is cropped in by the amount corrected.

## Inputs

- **image** (`Image`)
- **vertical** (`Float`, default 0.0): Fraction of the width the top (or bottom) edge is stretched by, per side x 2.
- **horizontal** (`Float`, default 0.0): The same for left and right.
- **method** (`String`, default bicubic, advanced)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.restore@1.0/Keystone`, category `restore/perspective`.

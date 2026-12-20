# Glare

Glow: keep the pixels brighter than the threshold (mean of R, G, B), blur them with a Gaussian of blur_radius and add the result to the image scaled by intensity.

## Inputs

- **image** (`Image`)
- **intensity** (`Float`, default 0.5): How much of the glow is added, 0 to 1.
- **threshold** (`Float`, default 0.7): Brightness from which a pixel glows, 0 to 1.
- **blur_radius** (`Float`, default 15.0)

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/Glare`, category `image/effects`.

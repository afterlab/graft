# Vignette

Darken towards the corners. Distance from the centre is normalised to the corner; the darkening starts at radius and reaches full intensity softness later.

## Inputs

- **image** (`Image`)
- **intensity** (`Float`, default 0.5): How dark the corners get, 0 to 1 (1 = black).
- **radius** (`Float`, default 0.8): Where the darkening starts, as a fraction of the way from the centre to a corner.
- **softness** (`Float`, default 0.5)

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/Vignette`, category `image/effects`.

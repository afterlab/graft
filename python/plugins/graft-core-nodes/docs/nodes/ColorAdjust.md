# Adjust colors

Basic colour correction. Exposure is in stops, hue in degrees; temperature (warm +) and tint (magenta +) scale red/blue and green; contrast pivots on mid grey; saturation works on Rec. 709 luma; sharpness mixes with a 3x3 smoothed copy (0 soft, 1 unchanged, 2 sharper). The optional curve is a master tone curve (control points, evaluated as a monotone cubic).

## Inputs

- **image** (`Image`)
- **exposure** (`Float`, default 0.0)
- **brightness** (`Float`, default 0.0)
- **contrast** (`Float`, default 1.0)
- **saturation** (`Float`, default 1.0)
- **gamma** (`Float`, default 1.0)
- **hue** (`Float`, default 0.0)
- **temperature** (`Float`, default 0.0)
- **tint** (`Float`, default 0.0)
- **sharpness** (`Float`, default 1.0)
- **curve** (`String`, default ""): Curve control points as JSON; empty = no curve.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/ColorAdjust`, category `image/adjust`.

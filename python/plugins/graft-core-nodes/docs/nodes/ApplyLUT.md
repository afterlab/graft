# Apply LUT

Apply a .cube colour lookup table (3-D with trilinear interpolation, or 1-D) and blend it in by strength.

## Inputs

- **image** (`Image`)
- **LUT** (`ModelFile<lut>`)
- **strength** (`Float`, default 1.0): Share of the result, 0 to 1 (0 = the original).

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/ApplyLUT`, category `image/adjust`.

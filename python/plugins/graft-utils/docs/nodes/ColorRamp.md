# Color ramp

Map the brightness (mean of R, G and B) of the image onto a two-colour ramp. Intensity mixes the mapped result with the original.

## Inputs

- **image** (`Image`)
- **preset** (`String`, default cool_to_warm)
- **intensity** (`Float`, default 1.0): Share of the result, 0 to 1 (0 = the original).

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/ColorRamp`, category `image/adjust`.

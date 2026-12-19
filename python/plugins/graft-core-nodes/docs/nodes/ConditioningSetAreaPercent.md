# Conditioning set area (percent)

Limit a conditioning to a rectangle given as fractions of the picture (0..1; x, y from the top left), so it fits any size, with a soft edge. On SD 1.x, SDXL, FLUX.1 and Z-Image that part of the one picture reads this prompt in attention; on other models the model runs on that part and the result is pasted back. Combine it with an unmasked prompt (Combine conditioning) for the rest of the picture.

## Inputs

- **conditioning** (`Conditioning<A>`)
- **x** (`Float`, default 0.0): Left edge as a fraction of the width, 0 to 1.
- **y** (`Float`, default 0.0): Top edge as a fraction of the height, 0 to 1.
- **width** (`Float`, default 0.5)
- **height** (`Float`, default 1.0)
- **strength** (`Float`, default 1.0): Weight of this prompt in its area (1 = normal).

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ConditioningSetAreaPercent`, category `conditioning`.

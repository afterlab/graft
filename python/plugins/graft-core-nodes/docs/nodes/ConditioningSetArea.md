# Conditioning set area

Limit a conditioning to a rectangle in pixels (x, y from the top left), with a soft edge. On SD 1.x, SDXL, FLUX.1 and Z-Image that part of the one picture reads this prompt in attention; on other models the model runs on that part and the result is pasted back. Combine it with an unmasked prompt (Combine conditioning) for the rest of the picture.

## Inputs

- **conditioning** (`Conditioning<A>`)
- **x** (`Int`, default 0): Left edge in pixels.
- **y** (`Int`, default 0): Top edge in pixels.
- **width** (`Int`, default 512)
- **height** (`Int`, default 512)
- **strength** (`Float`, default 1.0): Weight of this prompt in its area (1 = normal).

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ConditioningSetArea`, category `conditioning`.

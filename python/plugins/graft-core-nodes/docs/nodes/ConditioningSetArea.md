# Conditioning set area

Limit a conditioning to a rectangle in pixels (x, y from the top left): at sampling the model runs on that part of the picture with this prompt and the result is pasted back with a soft edge. Combine it with an unmasked prompt (Combine conditioning) for the rest of the picture.

## Inputs

- **conditioning** (`Conditioning<A>`)
- **x** (`Int`, default 0)
- **y** (`Int`, default 0)
- **width** (`Int`, default 512)
- **height** (`Int`, default 512)
- **strength** (`Float`, default 1.0)

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ConditioningSetArea`, category `conditioning`.

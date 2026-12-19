# Grain

Add film grain: Gaussian (sigma = intensity x 255) or uniform noise, grey or per channel. The noise comes from the seed, so a run is reproducible. GLSL shader has film grain with size and colour.

## Inputs

- **image** (`Image`)
- **intensity** (`Float`, default 0.1): Size of the noise as a share of the full range, 0 to 1.
- **grain type** (`String`, default gaussian)
- **monochrome** (`Bool`, default true)
- **seed** (`Seed`, default {"mode": "fixed", "value": 0})

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/Grain`, category `image/effects`.

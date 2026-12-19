# Chromatic aberration

Shift the red channel by (strength, angle) and the blue channel the opposite way. Offsets are whole pixels and the channels wrap around the edge. GLSL shader has a radial one.

## Inputs

- **image** (`Image`)
- **strength** (`Float`, default 5.0): How far the channels move, in pixels.
- **angle** (`Float`, default 0.0)

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/ChromaticAberration`, category `image/effects`.

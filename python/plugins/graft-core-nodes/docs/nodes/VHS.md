# VHS

A worn video-tape look: colour bleeding and a small colour offset (chroma runs in YIQ), softened luma, wobbling lines, a dragged tracking band at the bottom, scanlines, noise and bright dropout streaks. Every frame of a batch draws its own noise from the seed. GLSL shader has a lighter VHS look.

## Inputs

- **image** (`Image`)
- **bleed** (`Int`, default 6): Horizontal colour smear in pixels.
- **chroma_shift** (`Float`, default 3.0): Colour offset in pixels.
- **softness** (`Int`, default 1): Horizontal luma blur in pixels.
- **jitter** (`Float`, default 0.4)
- **tracking** (`Float`, default 0.3)
- **scanlines** (`Float`, default 0.25)
- **noise** (`Float`, default 0.2)
- **dropouts** (`Float`, default 0.2)
- **seed** (`Seed`, default {"mode": "fixed", "value": 0})

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/VHS`, category `image/effects`.

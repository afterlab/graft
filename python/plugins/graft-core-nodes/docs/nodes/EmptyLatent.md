# Empty latent

A zero latent of the given size for text-to-image (or text-to-video for a video family: `frames`). A bucket preset sets the size; `custom` uses width and height (multiples of 8, of 16 for FLUX).

## Inputs

- **arch** (`String`, default sdxl, advanced)
- **preset** (`String`, default 1024x1024)
- **width** (`Int`, default 1024): Used by the custom preset.
- **height** (`Int`, default 1024)
- **batch** (`Int`, default 1)
- **frames** (`Int`, default 33, advanced): Video families: pixel frames (the family's frame rule, e.g. 4n+1, rounds them down).

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.0/EmptyLatent`, category `latent/empty`.

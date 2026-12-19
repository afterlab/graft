# ASCII art

Redraw the image in text characters: each cell takes the character whose weight matches the cell's brightness, drawn in the cell's own colour (`source`) or in white, green or amber on black. The character ramp runs from dark to bright; the image keeps its size.

## Inputs

- **image** (`Image`)
- **cell** (`Int`, default 8): Cell width in pixels (a cell is twice as tall).
- **characters** (`String`, default  .:-=+*#%@): Characters from dark to bright (at least two).
- **color** (`String`, default source)
- **contrast** (`Float`, default 1.0)
- **invert** (`Bool`, default false)

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/AsciiArt`, category `image/effects`.

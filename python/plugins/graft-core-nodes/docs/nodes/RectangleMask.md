# Rectangle mask

A mask of the given size that is 1 inside a rectangle (fractions of the size, x, y from the top left) and 0 outside, with an optional soft edge in pixels: for regional prompts (Conditioning set mask) without painting a mask.

## Inputs

- **width** (`Int`, default 1024)
- **height** (`Int`, default 1024)
- **x** (`Float`, default 0.0): Left edge as a fraction of the width, 0 to 1.
- **y** (`Float`, default 0.0): Top edge as a fraction of the height, 0 to 1.
- **rect_width** (`Float`, default 0.5)
- **rect_height** (`Float`, default 1.0)
- **feather** (`Int`, default 0)

## Outputs

- **mask** (`Mask`)

Node type `graft.core@1.0/RectangleMask`, category `mask`.

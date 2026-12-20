# Paste image

Paste a source image onto a destination at (x, y) with a blend mode, an opacity and an optional mask (the mask has the source's size; other sizes are resampled). The source may reach past the edges. To mix two whole images, use Blend images.

## Inputs

- **destination** (`Image`)
- **source** (`Image`)
- **x** (`Int`, default 0): Pixels from the left edge (below 0: partly outside).
- **y** (`Int`, default 0): Pixels from the top edge (below 0: partly outside).
- **mask** (`Mask`, optional)
- **blend** (`String`, default normal)
- **opacity** (`Float`, default 1.0): 0 (invisible) to 1 (opaque).

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/ImageComposite`, category `image/blend`.

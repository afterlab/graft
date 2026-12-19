# Image grid

Lay a list of images out in rows of `columns`, left to right then top to bottom. Every cell has the size of the largest image; smaller ones are centred. The last row may be short (the rest is background).

## Inputs

- **images** (`List<Image>`)
- **columns** (`Int`, default 3)
- **spacing** (`Int`, default 8): Gap between the images in pixels.
- **background** (`String`, default #202020): Colour name or hex value.

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/ImageGrid`, category `image/transform`.

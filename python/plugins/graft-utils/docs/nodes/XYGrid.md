# XY grid

An image grid with a label above every column and beside every row, for comparing a sweep. `images` are read row by row; the column count is `columns`, or the number of x labels when `columns` is 0. With no y labels there is one label row only. An optional title sits on top.

## Inputs

- **images** (`List<Image>`)
- **x labels** (`List<String>`, optional)
- **y labels** (`List<String>`, optional)
- **columns** (`Int`, default 0): 0 = the number of x labels (or 3 without labels).
- **font size** (`Int`, default 32): Height of the labels in pixels.
- **title** (`String`, default ""): Optional line above the grid.
- **spacing** (`Int`, default 8, advanced): Gap between the images in pixels.
- **background** (`String`, default #202020, advanced)
- **text colour** (`String`, default #f0f0f0, advanced)

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.1/XYGrid`, category `image/transform`.

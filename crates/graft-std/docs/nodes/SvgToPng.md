# SVG to PNG

Draws an SVG file into a PNG picture for the picture nodes. Width and height 0 take the drawing's size; give one and the other keeps its shape; give both and the drawing is centred in the picture. The background fills what the drawing leaves; empty keeps it transparent. Scripts are not run and nothing outside the file is loaded.

## Inputs

- **file** (`File<image/svg+xml>`)
- **width** (`Int`, default 0)
- **height** (`Int`, default 0)
- **background** (`String`, default ""): #RRGGBB or #RRGGBBAA; empty keeps it transparent.

## Outputs

- **image** (`File<image/png>`)

Node type `graft.std@1.0/SvgToPng`, category `image/io`.

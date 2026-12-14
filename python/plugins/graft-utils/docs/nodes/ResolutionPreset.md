# Resolution preset

Width and height for a model family from an aspect ratio and a size in megapixels (1 = 1024x1024 pixels), both sides rounded to the family's pixel multiple (8 for SD 1.5 and SDXL, 16 for the transformer families). Megapixels 0 uses the family's own size. Connect an image to `match input` to take its aspect ratio instead. `custom` family uses the multiple below. Feed the outputs to Empty latent's width and height.

## Inputs

- **family** (`String`, default sdxl)
- **aspect** (`String`, default 1:1)
- **portrait** (`Bool`, default false): Swap width and height of the chosen aspect.
- **megapixels** (`Float`, default 0.0): 0 = the family's own size.
- **multiple** (`Int`, default 16, advanced): Pixel multiple of the custom family.
- **match input** (`Image`, optional): Take the aspect ratio from this image (its size is not used).

## Outputs

- **width** (`Int`)
- **height** (`Int`)

Node type `graft.utils@1.0/ResolutionPreset`, category `image/size`.

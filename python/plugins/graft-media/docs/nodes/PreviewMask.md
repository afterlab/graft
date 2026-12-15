# Preview mask

Show a mask as an 8-bit grayscale PNG (white = 1), or, in overlay mode, as the image with the mask tinted on top (the colour's alpha scales the tint). Masks of a different size than the image are resized to it; a batch of one repeats.

## Inputs

- **mask** (`Mask`)
- **image** (`Image`, optional): The picture the overlay is drawn on; required by overlay mode.
- **mode** (`String`, default mask)
- **color** (`String`, default #FF3B30AA): Overlay tint, #RRGGBBAA.

## Outputs

- **files** (`List<File<image/png>>`)

Node type `graft.media@1.0/PreviewMask`, category `preview`.

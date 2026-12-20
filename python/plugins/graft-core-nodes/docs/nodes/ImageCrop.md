# Crop image

Cut a rectangle out of an image, losslessly. A box that runs past the edge is trimmed to the image; from center treats x and y as the centre of the box. A box with no pixels inside the image is an error. The optional mask is cut with the image; with no mask the mask output is all ones.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): Cut with the image and returned as the mask output.
- **x** (`Int`, default 0): Left edge of the box (its centre with from center); the draw button beside it sets x, y, width and height on the image.
- **y** (`Int`, default 0): Top edge in pixels.
- **width** (`Int`, default 512)
- **height** (`Int`, default 512)
- **from center** (`Bool`, default false)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.core@1.0/ImageCrop`, category `image/transform`.

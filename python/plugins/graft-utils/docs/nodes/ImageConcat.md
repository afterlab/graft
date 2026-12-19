# Image concat

Join a list of images into one, side by side (right) or stacked (down). `resize` scales every image to the first one's height (right) or width (down); `pad` keeps sizes and centres each image on the background. Spacing is the gap in pixels.

## Inputs

- **images** (`List<Image>`)
- **direction** (`String`, default right)
- **match** (`String`, default resize)
- **spacing** (`Int`, default 0): Gap between the images in pixels.
- **background** (`String`, default #000000): Colour name or hex value.

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/ImageConcat`, category `image/transform`.

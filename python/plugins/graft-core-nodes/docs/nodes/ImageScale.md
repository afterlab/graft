# Scale image

Resize an image. Modes: to_size (width x height; a zero side keeps the aspect ratio), by_factor, fit_inside (largest size inside the box, aspect kept), fill_crop (covers the box and trims the overflow), longest_side and shortest_side (to size pixels) and megapixels. divisible_by rounds the result to a multiple (nearest, up or down). pad keeps the aspect ratio and letterboxes the picture to the exact size with a colour, the edge pixels or a mirror; pad_mask is 1 over the padding and x, y, content_width and content_height give the picture's box. Lanczos is exact (Pillow, in float); the other methods run on the device. The optional mask follows the same transform (padding is 0); with no mask the mask output is all ones.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): Scaled with the image and returned as the mask output.
- **mode** (`String`, default by_factor)
- **width** (`Int`, default 1024): Target width (to_size, fit_inside, fill_crop).
- **height** (`Int`, default 1024): Target height (to_size, fit_inside, fill_crop).
- **factor** (`Float`, default 2.0): For by_factor.
- **size** (`Int`, default 1024): For longest_side and shortest_side.
- **megapixels** (`Float`, default 1.0): For megapixels.
- **method** (`String`, default lanczos)
- **crop** (`String`, default none)
- **divisible_by** (`Int`, default 1): Round the output size to a multiple of this.
- **round** (`String`, default nearest): How divisible_by rounds.
- **pad** (`Bool`, default false): Letterbox the picture, aspect kept, to the exact output size.
- **pad_mode** (`String`, default color)
- **pad_color** (`String`, default #000000): Padding colour for pad_mode = color.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)
- **pad_mask** (`Mask`)
- **x** (`Int`)
- **y** (`Int`)
- **content_width** (`Int`)
- **content_height** (`Int`)

Node type `graft.core@1.0/ImageScale`, category `image/transform`.

# Text image

Draw text onto a canvas of the given size: a transparent one (the mask is the text's alpha) or on a background colour. Connect the image and mask to Overlay video to place a title yourself.

## Inputs

- **text** (`String`, default Title)
- **width** (`Int`, default 1920)
- **height** (`Int`, default 1080)
- **background** (`String`, default ""): Background colour; empty = transparent (mask 0 outside the text).
- **anchor** (`String`, default center)
- **margin** (`Float`, default 6.0, advanced): Distance from the edge, percent of the height.
- **font** (`String`, default Inter): Inter, Inter Medium, Inter SemiBold, or the name of a font file in fonts_folder.
- **fonts_folder** (`String`, default "", advanced): A folder of .ttf / .otf / .ttc fonts (sub-folders too). See List fonts.
- **size** (`Float`, default 8.0): Text height as a percentage of the frame height.
- **color** (`String`, default #ffffff): Colour name or hex (#rrggbb or #rrggbbaa).
- **stroke_color** (`String`, default #000000, advanced)
- **stroke** (`Float`, default 6.0, advanced): Outline width, percent of the text height.
- **shadow** (`Bool`, default true, advanced)
- **box_color** (`String`, default "", advanced): Colour of a box behind the text (empty = none).
- **align** (`String`, default center, advanced): Alignment of the lines of a multi-line text.
- **max_width** (`Float`, default 80.0, advanced): Wrap lines at this percentage of the frame width.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.media@1.0/TextImage`, category `video/text`.

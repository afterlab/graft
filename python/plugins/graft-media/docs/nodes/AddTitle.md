# Add title

Burn a title into a video from start to end (seconds; end 0 = to the end) with fade in and out. The text is drawn at the anchor with the chosen font, colour, outline, shadow and optional box. Size and margin are percentages of the frame height, so a style works at any resolution. Audio and frame rate are kept.

## Inputs

- **video** (`Video`)
- **text** (`String`, default Title)
- **anchor** (`String`, default center)
- **start** (`Float`, default 0.0): Seconds.
- **end** (`Float`, default 0.0): Seconds; 0 = to the end of the clip.
- **fade_in** (`Float`, default 0.5): Seconds.
- **fade_out** (`Float`, default 0.5): Seconds.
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

- **video** (`Video`)

Node type `graft.media@1.0/AddTitle`, category `video/text`.

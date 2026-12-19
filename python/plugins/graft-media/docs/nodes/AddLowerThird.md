# Add lower third

Burn a name plate into a video: a name line over a smaller role line on a translucent panel with an accent bar, sliding in from the left over slide seconds and out again at the end of its time. Shown from start for duration seconds (0 = to the end).

## Inputs

- **video** (`Video`)
- **name** (`String`, default Name)
- **role** (`String`, default ""): Second, smaller line (empty = none).
- **start** (`Float`, default 1.0): Seconds.
- **duration** (`Float`, default 4.0): Seconds; 0 = to the end of the clip.
- **slide** (`Float`, default 0.5): Seconds to slide in and out.
- **accent_color** (`String`, default #ff7a1a)
- **panel_color** (`String`, default #000000b0): Empty = no panel.
- **anchor** (`String`, default bottom-left)
- **margin** (`Float`, default 8.0, advanced): Distance from the edge, percent of the height.
- **font** (`String`, default Inter): Inter, Inter Medium, Inter SemiBold, or the name of a font file in fonts_folder.
- **fonts_folder** (`String`, default "", advanced): A folder of .ttf / .otf / .ttc fonts (sub-folders too). See List fonts.
- **size** (`Float`, default 4.5): Text height as a percentage of the frame height.
- **color** (`String`, default #ffffff): Colour name or hex (#rrggbb or #rrggbbaa).
- **stroke_color** (`String`, default #000000, advanced)
- **stroke** (`Float`, default 0.0, advanced): Outline width, percent of the text height.
- **shadow** (`Bool`, default true, advanced)

## Outputs

- **video** (`Video`)

Node type `graft.media@1.0/AddLowerThird`, category `video/text`.

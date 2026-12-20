# Burn subtitles

Draw subtitles into the frames. Give an SRT or WebVTT file, or paste SRT / WebVTT text or a JSON list of {start, end, text} cues (seconds); offset shifts every cue (seconds, negative = earlier). Cues are drawn at the anchor with the chosen font, outline and box; size and margin are percentages of the frame height. Audio is kept.

## Inputs

- **video** (`Video`)
- **file** (`File<text/*>`, optional)
- **text** (`String`, optional): Pasted subtitles, used when no file is given.
- **offset** (`Float`, default 0.0): Seconds added to every cue time.
- **anchor** (`String`, default bottom-center)
- **margin** (`Float`, default 6.0, advanced): Distance from the edge, percent of the height.
- **font** (`String`, default Inter): Inter, Inter Medium, Inter SemiBold, or the name of a font file in fonts_folder.
- **fonts_folder** (`String`, default "", advanced): A folder of .ttf / .otf / .ttc fonts (sub-folders too). See List fonts.
- **size** (`Float`, default 4.5): Text height as a percentage of the frame height.
- **color** (`String`, default #ffffff): Colour name or hex (#rrggbb or #rrggbbaa).
- **stroke_color** (`String`, default #000000, advanced)
- **stroke** (`Float`, default 8.0, advanced): Outline width, percent of the text height.
- **shadow** (`Bool`, default true, advanced)
- **box_color** (`String`, default #00000099, advanced): Colour of a box behind the text (empty = none).
- **align** (`String`, default center, advanced): Alignment of the lines of a multi-line text.
- **max_width** (`Float`, default 80.0, advanced): Wrap lines at this percentage of the frame width.

## Outputs

- **video** (`Video`)
- **cue_count** (`Int`)

Node type `graft.media@1.0/BurnSubtitles`, category `video/subtitles`.

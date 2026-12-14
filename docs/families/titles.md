# Titles, lower thirds and subtitles

Nodes in the Graft media pack, category Video > Titles and subtitles. They draw text into the frames of a Video value with Pillow
on the CPU; audio and frame rate are kept. The example is `python/plugins/graft-media/examples/video-titles.graft`.

| Node | What it does |
|---|---|
| Add title | Text at an anchor from a start to an end time (seconds), with fade in and out. |
| Add lower third | Name line over a smaller role line on a translucent panel with an accent bar; slides in from the side and out again. |
| Burn subtitles | SRT or WebVTT (a file or pasted text), or a JSON list of start / end / text cues in seconds; `offset` shifts every cue. |
| Text image | The same text style on a transparent or coloured canvas; image and mask feed Overlay video. |
| List fonts | The font names the other nodes accept. |

## Fonts

`font` is a name: Inter, Inter Medium or Inter SemiBold (bundled, SIL OFL, see `assets/fonts`), or the file name or family name of a font in
`fonts_folder` (.ttf, .otf, .ttc, sub-folders included). A font file path also works. A font in the folder wins over a bundled one of
the same name. An unknown name stops the run and lists the available fonts.

## Defaults and limits

- Text size, outline and margins are percentages of the frame height (and wrap width of the frame width), so one style fits any resolution.
- Colours are names or hex (`#rrggbb`, `#rrggbbaa`); an empty box colour means no box.
- The video must fit in memory (a lazy clip is decoded when the node reads it); for long clips use the chunk nodes.
- Text is laid out by Pillow's basic layout: no right-to-left shaping or complex scripts, no per-word karaoke highlight, no italic markup in cues (tags are dropped).

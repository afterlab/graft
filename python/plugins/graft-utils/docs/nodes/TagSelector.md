# Tag selector

Look a key up in a table of sections. Presets are written as `[Key]` followed by its text (the lines of a section are joined with commas), or as `Key: text` lines when there are no sections. Matching ignores case and surrounding spaces; a key that is not found gives the default value.

## Inputs

- **trigger word** (`String`, default ""): The key to look up.
- **presets** (`String`, default [Superman]
movie, superhero, dc, comic, blue, red

[Batman]
dark, knight, gotham, rich, black

[Wonder Woman]
amazon, warrior, princess, tiara)
- **default value** (`String`, optional, default ""): Returned when the key is not found.

## Outputs

- **selected tags** (`String`)

Node type `graft.utils@1.0/TagSelector`, category `text/select`.

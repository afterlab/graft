# Ideogram 4.6 caption

Write the JSON caption Ideogram 4.6 reads from fields, in the release's key order. Elements: one per line, 'text: <the words> | <how they look> | #RRGGBB, ...' for lettering, '<description> | #RRGGBB, ...' for anything else (colours optional, at most 5 an element and 16 for the style).

## Inputs

- **description** (`String`, default ""): What the picture is, in a sentence or two.
- **style** (`String`, default photo)
- **look** (`String`, default ""): photo: camera and lens; art: the art style.
- **aesthetics** (`String`, default "")
- **lighting** (`String`, default "")
- **medium** (`String`, default ""): photograph, oil painting, 3D render, ...
- **colours** (`String`, default ""): Style palette: #RRGGBB, comma separated.
- **background** (`String`, default "")
- **elements** (`String`, default "")

## Outputs

- **text** (`String`)

Node type `graft.core@1.0/Ideogram46Caption`, category `text/combine`.

# FLUX 3 layout box

Place one element of a FLUX 3 picture: a box (x0, y0, x1, y1 in 0..1) and what goes there. Chain several; the layout goes to the FLUX 3 prompt upsampler (which writes the caption around the boxes and keeps them exactly) or to Text encode (FLUX 3) (cite each box in the prompt as <id>). source target adds a new element; reference N moves or keeps an element of reference picture N (its box in that picture is source_box).

## Inputs

- **layout** (`String`, optional): Boxes so far (chain FLUX 3 layout box nodes).
- **id** (`String`, default ""): A short id such as cup_1 (empty: obj_<n>).
- **description** (`String`, default ""): What the element is and looks like.
- **box** (`String`, default 0.25, 0.25, 0.75, 0.75): Where it goes in the output: x0, y0, x1, y1 in 0..1 (empty: removed, for a reference element).
- **source** (`String`, default target): target: new content; reference N: from that picture.
- **source_box** (`String`, default "", advanced): Its box in the reference picture (x0, y0, x1, y1 in 0..1), for a reference source.

## Outputs

- **layout** (`String`)

Node type `graft.flux2@1.0/Flux3LayoutBox`, category `conditioning/guidance`.

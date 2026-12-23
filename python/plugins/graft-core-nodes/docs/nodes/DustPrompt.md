# Dust prompt

Lay out a prompt for Sandflow's Dust as its model card does: a one-line header (form, joints, and the size as a bounding box or the largest dimension, in millimetres, z up), then up to four pictures of one object or a text. Pictures are flattened on white (their alpha, when connected) and fitted to at most 512 x 512 pixels, sides multiples of 32. One photo: the whole object on a plain light background, seen from three-quarters above. Four views of a mesh: views A to D at azimuth 45, 225, 135 and 315 degrees, elevation +35.26, +35.26, -35.26 and -35.26. Text: what the object is, then what it looks like. Pictures or a text, not both.

## Inputs

- **view A** (`Image`, optional): The picture (a photo, a reference sheet or view A).
- **view B** (`Image`, optional): View B of the object.
- **view C** (`Image`, optional): View C of the object.
- **view D** (`Image`, optional): View D of the object.
- **alpha A** (`Mask`, optional, advanced): Transparency of view A (Load image's mask, 1 = opaque): transparent pixels become white.
- **alpha B** (`Mask`, optional, advanced): Transparency of view B (Load image's mask, 1 = opaque): transparent pixels become white.
- **alpha C** (`Mask`, optional, advanced): Transparency of view C (Load image's mask, 1 = opaque): transparent pixels become white.
- **alpha D** (`Mask`, optional, advanced): Transparency of view D (Load image's mask, 1 = opaque): transparent pixels become white.
- **text** (`String`, default ""): With no picture: what the object is, then what it looks like, in English.
- **form** (`String`, default parts): parts: one function per part of the object; flat: one solid built like a CAD feature tree.
- **joints** (`Bool`, default false): Ask for the joints between parts (hinges, sliders).
- **largest dimension (mm)** (`Float`, default 0.0): Length of the longest side in millimetres; 0 lets Dust choose. Not with bbox.
- **bounding box (mm)** (`String`, default "", advanced): Target box in millimetres, z up: min x y z then max x y z (six numbers). Empty: none. Not with the largest dimension.

## Outputs

- **prompt** (`String`)
- **views** (`List<Image>`)
- **header** (`String`)

Node type `graft.core@1.0/DustPrompt`, category `3d/dust`.

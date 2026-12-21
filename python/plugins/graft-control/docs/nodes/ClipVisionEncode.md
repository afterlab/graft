# CLIP vision encode

Run pictures through an image encoder. crop center takes the largest centred square first; none gives the whole picture to the encoder's own resize (a non-square picture is stretched to the square input).

## Inputs

- **CLIP vision** (`Opaque<graft.control.clip_vision>`)
- **image** (`Image`): One or more pictures (a batch).
- **crop** (`String`, default center)

## Outputs

- **CLIP vision output** (`Opaque<graft.control.clip_vision_output>`)

Node type `graft.control@1.0/ClipVisionEncode`, category `conditioning/style`.

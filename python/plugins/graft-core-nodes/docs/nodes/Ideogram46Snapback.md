# Ideogram 4.6 snapback

Bring an edit back to the reference picture's size (bicubic) and, where the edit changed nothing, back to the reference's own pixels: the change against the reference (blurred) above threshold, or the mask, marks what changed; feather blends it in, after the edit's colours are matched to the reference around it. As the release's pipeline does for an edit. Off: only the resize.

## Inputs

- **image** (`Image`): The edit.
- **reference** (`Image`): The first reference picture, as loaded.
- **mask** (`Mask`, optional): Also counted as changed (1 = changed).
- **enabled** (`Bool`, default true)
- **threshold** (`Float`, default 15.0, advanced): Mean change over RGB (0-255) that counts as changed.
- **blur** (`Float`, default 8.0, advanced): Gaussian sigma of the change map, pixels.
- **feather** (`Float`, default 60.0, advanced): Width of the blend, pixels.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/Ideogram46Snapback`, category `image/blend`.

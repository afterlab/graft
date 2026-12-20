# Crop and pad video

Cut pixels off the sides of every frame (crop), then add a border of a colour (pad). Both are in pixels per side.

## Inputs

- **video** (`Video`)
- **crop_left** (`Int`, default 0)
- **crop_top** (`Int`, default 0)
- **crop_right** (`Int`, default 0)
- **crop_bottom** (`Int`, default 0)
- **pad_left** (`Int`, default 0)
- **pad_top** (`Int`, default 0)
- **pad_right** (`Int`, default 0)
- **pad_bottom** (`Int`, default 0)
- **pad_color** (`String`, default #000000): Hex colour of the padding, like #202020.

## Outputs

- **video** (`Video`)
- **width** (`Int`)
- **height** (`Int`)

Node type `graft.media@1.0/CropPadVideo`, category `video`.

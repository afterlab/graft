# Tile resample

The control image of a tile ControlNet: the image scaled down by `downscale` and back up, then blurred by `blur` (sigma in pixels at the working resolution). With the defaults the map is the image itself. Runs on the CPU.

## Inputs

- **image** (`Image`)
- **downscale** (`Float`, default 1.0): Shrink factor before scaling back up (1 = none).
- **blur** (`Float`, default 0.0): Gaussian blur sigma in pixels.
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): Tile resampling always runs on the CPU.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/TileResample`, category `control/preprocessors`.

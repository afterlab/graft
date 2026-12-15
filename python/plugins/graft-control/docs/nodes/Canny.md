# Canny edges

Canny edge map for ControlNets: white edges on black, same size as the input. Resolution is the short side the detector runs at (0 = input size); the map is resized back to the input size. Runs on the CPU.

## Inputs

- **image** (`Image`)
- **low** (`Int`, default 100): Lower hysteresis threshold.
- **high** (`Int`, default 200): Upper hysteresis threshold.
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): Canny always runs on the CPU.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/Canny`, category `control/preprocessors`.

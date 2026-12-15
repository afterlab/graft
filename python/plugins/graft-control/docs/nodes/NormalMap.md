# Normal map

Normal map from a depth map (the output of a depth preprocessor, near = white): Sobel slopes of the depth drawn as colours, by default those the normal-map ControlNets read. Strength scales the relief. Runs on the CPU.

## Inputs

- **depth** (`Image`): A depth map, near = white (Depth map or Depth map (Depth Anything 3) output).
- **method** (`String`, default sobel): How slopes are measured.
- **strength** (`Float`, default 1.0): Relief: a depth change of 1 over this many short sides of the image is a 45 degree slope. Negative flips it.
- **convention** (`String`, default controlnet): What the colours mean. controlnet: red = left, green = up, as the normal-map ControlNets were trained (normalbae). opengl: red = right, green = up. directx: red = right, green = down.
- **smooth** (`Float`, default 6.0, advanced): Blur sigma in pixels at a 1024 short side, applied to the depth first. Depth networks leave a fine grain that a ControlNet reads as hatching; lower it for more relief detail. A depth map with only 8-bit levels (a saved PNG) has its steps smoothed within half a level before that.
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/NormalMap`, category `control/preprocessors`.

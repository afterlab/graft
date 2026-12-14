# Normal map

Normal map from a depth map (the output of a depth preprocessor, near = white): Sobel slopes of the depth drawn as colours. Strength scales the relief; OpenGL has green up, DirectX green down. Runs on the CPU.

## Inputs

- **depth** (`Image`): A depth map, near = white (Depth map or Depth map (Depth Anything 3) output).
- **method** (`String`, default sobel): How slopes are measured.
- **strength** (`Float`, default 1.0): Relief: a depth change of 1 over this many short sides of the image is a 45 degree slope. Negative flips it.
- **convention** (`String`, default opengl): opengl: green = up. directx: green = down.
- **smooth** (`Float`, default 1.0, advanced): Blur sigma in pixels at a 1024 short side, applied to the depth first (removes 8-bit banding).
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/NormalMap`, category `control/preprocessors`.

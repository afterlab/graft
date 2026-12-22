# ObsSplat upscale video

Upscale a video x2, x4, x6 or x8 and, with time above 1, add frames between its frames (T frames give (T - 1) x time + 1 at the frame rate x time) with ObsSplat. The core grid is x4: x2 is its bicubic reduction, x6 and x8 its learned refinement. Long clips go through in windows of 20 frames, large frames in overlapping tiles sized from the free card memory. A hard cut between shots (auto: when time is above 1) holds the frames on both sides instead of blending them. The sound is kept. Upscaled text and faces are a reconstruction, not a recording.

## Inputs

- **model** (`Model<obssplat>`)
- **video** (`Video`)
- **scale** (`Int`, default 4): Spatial factor: 2, 4, 6 or 8.
- **time** (`Int`, default 1): Temporal factor: output frames per input frame interval (1 = the same frame rate; 2, 4 and 8 are the usual choices).
- **scene_cuts** (`String`, default auto): Split at hard cuts and hold the frames across them instead of blending two shots: auto = on when time is above 1.
- **tile** (`Int`, default 0): Tile size in input pixels (with 32 px overlap and 16 px of context); 0 = the largest that fits the free card memory (up to 448).
- **Region** (`String`, default "", advanced): Only this region of the frame: x0, y0, x1, y1 as 0..1 fractions (or input pixels); empty = the whole frame. The output is the region's size x scale.
- **LoRA** (`ModelFile<lora>`, optional, advanced): An ObsSplat LoRA adapter (.lora.safetensors of the obssplat_lora format) merged into the weights in float32.
- **LoRA strength** (`Float`, default 1.0, advanced)
- **exposure** (`Float`, default 0.0, advanced): The fraction of the frame interval the shutter was open, when known (1/60 s at 30 fps = 0.5); 0 = unknown.

## Outputs

- **video** (`Video`)

Node type `graft.restore@1.0/ObsSplatUpscaleVideo`, category `restore/obssplat`.

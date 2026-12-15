# Scribble

Scribble map for ControlNets: white strokes on black. hed and pidinet use soft-edge weights (HED or PiDiNet) and the reference non-maximum suppression; xdog needs no weights. Thin keeps one-pixel lines.

## Inputs

- **image** (`Image`)
- **mode** (`String`, default hed): Where the strokes come from.
- **model** (`ModelFile<annotator>`, optional): HED or PiDiNet weights for the mode (not used by xdog).
- **threshold** (`Float`, default 0.5): Edge strength a stroke must reach (xdog: how strong a line must be).
- **thin** (`Bool`, default false): Reduce strokes to one-pixel lines.
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/Scribble`, category `control/preprocessors`.

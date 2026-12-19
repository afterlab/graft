# Soft edges (HED)

HED soft edge map for ControlNets, white edges on black. Safe mode quantises and blurs the edges like the reference preprocessor. The weights are a safetensors file or a pickle that holds only weights.

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<annotator>`): HED annotator weights.
- **safe** (`Bool`, default true): Quantise and blur the edges (fewer noisy fine edges).
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/SoftEdge`, category `control/preprocessors`.

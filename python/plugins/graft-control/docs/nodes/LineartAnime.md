# Line art (anime)

Clean line art from an illustration or anime picture for line-art ControlNets, white lines on black unless invert is off. Uses the Anime2Sketch generator; the weights are a safetensors file or a pickle that holds only weights.

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<annotator>`): Anime2Sketch generator weights.
- **invert** (`Bool`, default true): White lines on black (the ControlNet convention); off = dark lines on white.
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/LineartAnime`, category `control/preprocessors`.

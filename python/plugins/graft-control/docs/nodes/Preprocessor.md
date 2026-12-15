# Preprocessor

Every control preprocessor behind one mode switch: canny, depth, lineart, lineart_anime, openpose, softedge, tile, normal, scribble, mlsd, seg. Each mode runs with its node's defaults; weights go in model (openpose also pose_model). Use the single nodes for their other settings.

## Inputs

- **image** (`Image`)
- **mode** (`String`, default canny): Which preprocessor to run.
- **model** (`ModelFile<annotator>`, optional): The annotator weights of the mode (none for canny, tile, scribble without HED).
- **pose_model** (`ModelFile<annotator>`, optional): openpose only: the whole-body pose model (model is the person detector).
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/Preprocessor`, category `control/preprocessors`.

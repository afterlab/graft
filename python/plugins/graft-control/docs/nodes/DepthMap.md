# Depth map (Depth Anything V2)

Depth Anything V2 depth map for ControlNets: relative inverse depth normalised to 0..1 per image, near = white. Needs the annotator in Hugging Face layout (config.json next to model.safetensors).

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<annotator>`): Depth Anything V2 annotator (Hugging Face layout).
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/DepthMap`, category `control/preprocessors`.

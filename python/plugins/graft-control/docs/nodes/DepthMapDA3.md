# Depth map (Depth Anything 3)

Depth Anything 3 depth map for ControlNets and depth-aware nodes: true depth turned into a map normalised to 0..1 per image (near = white by default), plus a confidence map. Takes the model.safetensors of DA3-SMALL, DA3-LARGE or DA3MONO-LARGE; sky in the mono variants is drawn as the farthest depth. For DA3-LARGE-1.1 the model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0: commercial use is not settled.

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<annotator>`): Depth Anything 3 annotator (model.safetensors).
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **mapping** (`String`, default inverse, advanced): inverse maps 1/depth like the ControlNet depth annotators; linear maps the depth itself.
- **normalize** (`String`, default percentile, advanced): percentile ignores the extreme 1% at each end; min-max stretches the full range.
- **near_white** (`Bool`, default true): Near is white (the ControlNet convention); off draws near as black.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)
- **confidence** (`Image`)

Node type `graft.control@1.1/DepthMapDA3`, category `control/preprocessors`.

# Segmentation (ADE20K)

Semantic segmentation map for segmentation ControlNets: each pixel drawn in the colour of its ADE20K class. Needs UperNet ConvNeXt weights in Hugging Face layout (config.json next to the weights).

## Inputs

- **image** (`Image`)
- **model_type** (`String`, default upernet_convnext_small): The network family of the weights.
- **model** (`ModelFile<annotator>`): UperNet ConvNeXt annotator (Hugging Face layout).
- **resolution** (`Int`, default 512): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/Segmentation`, category `control/preprocessors`.

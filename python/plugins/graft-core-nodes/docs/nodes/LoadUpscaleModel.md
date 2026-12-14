# Load upscale model

Read an image upscaling model (ESRGAN family, SwinIR, and the other architectures spandrel supports). Safetensors and pickle (.pth, .pt) files both load, with no approval.

## Inputs

- **file** (`ModelFile<upscale>`)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **upscale_model** (`Opaque<graft.core.upscale_model>`)

Node type `graft.core@1.0/LoadUpscaleModel`, category `loaders/upscale-model`.

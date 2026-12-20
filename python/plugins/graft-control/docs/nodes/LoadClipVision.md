# Load CLIP vision

Read an image encoder: SigLIP so400m-patch14-384 (FLUX.1 Redux), or a CLIP / SigLIP2 vision tower in the Hugging Face layout.

## Inputs

- **file** (`ModelFile<clip_vision>`)
- **dtype** (`String`, default auto, advanced): Compute dtype of the tower (auto: fp16).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **clip_vision** (`Opaque<graft.control.clip_vision>`)

Node type `graft.control@1.1/LoadClipVision`, category `loaders/clip-vision`.

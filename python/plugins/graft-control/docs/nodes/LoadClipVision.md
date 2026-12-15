# Load CLIP vision

Read an image encoder: SigLIP so400m-patch14-384 (FLUX.1 Redux), or a CLIP / SigLIP2 vision tower in the Hugging Face layout.

## Inputs

- **file** (`ModelFile<clip_vision>`)
- **dtype** (`String`, default fp16, advanced): Compute dtype of the tower.

## Outputs

- **clip_vision** (`Opaque<graft.control.clip_vision>`)

Node type `graft.control@1.0/LoadClipVision`, category `loaders/clip-vision`.

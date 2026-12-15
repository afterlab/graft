# SAM segment

Refine detections with Segment Anything: every box (plus a point at its centre) becomes the prompt of one mask. Without a SAM file the detections pass through unchanged. `mask_threshold` is the logit above which a pixel belongs to the mask.

## Inputs

- **image** (`Image`)
- **SAM** (`ModelFile<sam>`, optional)
- **detections** (`Opaque<graft.detect.detections>`)
- **mask_threshold** (`Float`, default 0.0)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **detections** (`Opaque<graft.detect.detections>`)
- **mask** (`Mask`)

Node type `graft.detect@1.0/SamSegment`, category `detail/detect`.

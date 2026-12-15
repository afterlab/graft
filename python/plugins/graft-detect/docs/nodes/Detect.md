# Detect

Find objects with an ultralytics detector (box or segmentation model). Returns every instance above the score threshold as detections and the union of their masks (filled boxes for a box detector). `labels` keeps only the listed classes (comma separated names). Pickle (.pt) detector files load directly, with no approval.

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<detector>`)
- **threshold** (`Float`, default 0.5)
- **labels** (`String`, default ""): Comma separated class names to keep; empty keeps all.
- **max_detections** (`Int`, default 20)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **detections** (`Opaque<graft.detect.detections>`)
- **mask** (`Mask`)

Node type `graft.detect@1.0/Detect`, category `detail/detect`.

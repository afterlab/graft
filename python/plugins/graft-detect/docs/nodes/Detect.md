# Detect objects (YOLO)

Find objects with an ultralytics detector (box or segmentation model). Returns every instance above the score threshold as detections and the union of their masks (filled boxes for a box detector). `labels` keeps only the listed classes (comma separated names). A .pt file may hold weights and ultralytics network layers; one that holds anything else is refused.

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<detector>`)
- **threshold** (`Float`, default 0.5): Lowest score kept, 0 to 1.
- **labels** (`String`, default ""): Comma separated class names to keep; empty keeps all.
- **max_detections** (`Int`, default 20)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **detections** (`Opaque<graft.detect.detections>`)
- **mask** (`Mask`)
- **labels** (`List<String>`)
- **scores** (`List<Float>`)
- **boxes** (`String`)

Node type `graft.detect@1.1/Detect`, category `detail/detect`.

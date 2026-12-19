# SAM 3 segment

Segment Anything 3: find every instance that matches a text prompt, exemplar boxes, or both, with one mask each. Points keep or drop instances (a positive point keeps the instances it lands on, a negative point drops them); with points alone the detector looks for objects and the points choose. `exemplar` takes detections (from Detect or an earlier SAM 3 run) as positive boxes. Scores are the box score times the model's presence score.

## Inputs

- **image** (`Image`)
- **SAM 3** (`ModelFile<sam>`)
- **text** (`String`, default ""): What to find, as a short noun phrase ("person", "red jacket"). Every matching instance is returned.
- **boxes** (`String`, default ""): Exemplar boxes `x0,y0,x1,y1; ...` in pixels or 0..1 fractions: find everything that looks like what is inside.
- **negative_boxes** (`String`, default "", advanced): Boxes around things that must not be matched, same format.
- **points** (`String`, default ""): Points `x,y; ...` on the wanted instances: only instances containing one of them are kept.
- **negative_points** (`String`, default ""): Points `x,y; ...` on unwanted instances: instances containing one of them are dropped.
- **exemplar** (`Opaque<graft.detect.detections>`, optional)
- **threshold** (`Float`, default 0.5): Lowest score kept, 0 to 1.
- **max_instances** (`Int`, default 20)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **masks** (`List<Mask>`)
- **detections** (`Opaque<graft.detect.detections>`)
- **scores** (`List<Float>`)
- **mask** (`Mask`)

Node type `graft.detect@1.0/Sam3Segment`, category `detail/detect`.

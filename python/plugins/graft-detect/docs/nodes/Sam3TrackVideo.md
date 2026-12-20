# SAM 3 track video

Follow objects through a clip. The objects are found on `prompt_frame` from a text prompt, exemplar boxes, points or given masks; the clip is then walked forward to the last frame and backward to the first, matching each object to the detection that overlaps its previous mask most. An object with no match on a frame has an empty mask there. Detections per frame carry the object number as their class. Tracking is by detection, so it needs SAM 3 to see the object on every frame.

## Inputs

- **frames** (`Image`): The frames of the clip (Load Video's frames).
- **SAM 3** (`ModelFile<sam>`)
- **prompt_frame** (`Int`, default 0): The frame the prompt is given on; 0 is the first.
- **text** (`String`, default ""): What to find, as a short noun phrase ("person", "red jacket"). Every matching instance is returned.
- **boxes** (`String`, default ""): Exemplar boxes `x0,y0,x1,y1; ...` in pixels or 0..1 fractions: find everything that looks like what is inside.
- **negative_boxes** (`String`, default "", advanced): Boxes around things that must not be matched, same format.
- **points** (`String`, default ""): Points `x,y; ...` on the wanted instances: only instances containing one of them are kept.
- **negative_points** (`String`, default ""): Points `x,y; ...` on unwanted instances: instances containing one of them are dropped.
- **masks** (`Mask`, optional): One mask per object on the prompt frame; they are the starting masks.
- **threshold** (`Float`, default 0.5): Lowest score kept, 0 to 1.
- **max_instances** (`Int`, default 20)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **masks** (`List<Mask>`)
- **detections** (`List<Opaque<graft.detect.detections>>`)
- **mask** (`Mask`)

Node type `graft.detect@1.1/Sam3TrackVideo`, category `detail/detect`.

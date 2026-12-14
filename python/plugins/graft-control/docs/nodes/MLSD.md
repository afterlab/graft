# Line segments (M-LSD)

Straight line segment map for the MLSD ControlNet (rooms, buildings, furniture): white lines on black, from the M-LSD large network. Raise score_thr or dist_thr to keep fewer, longer lines.

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<annotator>`): M-LSD large annotator weights (mlsd_large_512_fp32).
- **score_thr** (`Float`, default 0.1): Minimum line score.
- **dist_thr** (`Float`, default 20.0): Minimum segment length, in pixels of the network's 512x512 input.
- **resolution** (`Int`, default 512): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/MLSD`, category `control/preprocessors`.

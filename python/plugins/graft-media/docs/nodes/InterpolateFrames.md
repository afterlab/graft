# Interpolate frames

Add in-between frames to a video with RIFE (4.25, 4.26, heavy and lite files) or FILM; the network is read from the file. The multiplier (2 = one new frame between each pair) or a target frame rate sets the new rate, which Save video writes. A cut between two shots (a large change between neighbours, see scene_change_threshold) repeats the nearer frame instead of blending. Audio passes through unchanged.

## Inputs

- **video** (`Video`)
- **model** (`ModelFile<frame_interp>`): A RIFE or FILM file.
- **multiplier** (`Int`, default 2): Output frame rate = input rate x multiplier (2, 4 and 8 are the usual choices). Ignored when target_fps is set.
- **Target FPS** (`Float`, default 0.0, advanced): Resample to this frame rate instead (frames are placed at their exact times); 0 = use the multiplier.
- **scene_change_threshold** (`Float`, default 0.3, advanced): Mean difference (0..1) between neighbouring frames above which they are treated as a cut; 0 turns detection off.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **video** (`Video`)

Node type `graft.media@1.0/InterpolateFrames`, category `video`.

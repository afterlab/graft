# Stabilize

Remove camera shake from a batch of consecutive frames. Uses ffmpeg's two-pass vidstab when the build has it (best), otherwise the simpler deshake filter. `smoothing` is how many frames each side the camera path is averaged over; `zoom` crops in by that percent to hide the moving borders (negative zooms out and leaves them as black). Needs at least a few frames to do anything.

## Inputs

- **frames** (`Image`)
- **smoothing** (`Int`, default 10)
- **shakiness** (`Int`, default 5): How shaky the footage is (vidstab detection).
- **zoom** (`Float`, default 0.0): Percent.

## Outputs

- **frames** (`Image`)

Node type `graft.restore@1.0/Stabilize`, category `restore/prepass`.

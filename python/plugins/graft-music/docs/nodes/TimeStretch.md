# Time stretch

Change a clip's speed without changing its pitch (WSOLA). Give a speed factor, or a source and target BPM (target / source is the factor).

## Inputs

- **audio** (`Audio`)
- **speed** (`Float`, default 1.0): 2 = twice as fast (half the length).
- **source_bpm** (`Float`, default 0.0): With target_bpm: replaces speed.
- **target_bpm** (`Float`, default 0.0)

## Outputs

- **audio** (`Audio`)

Node type `graft.music@1.0/TimeStretch`, category `music/tools`.

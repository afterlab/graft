# Join on beats

Join two clips at a beat or bar of the first: the first is cut at the last whole bar (or beat) before its end, the second starts there, with a crossfade of a number of beats. The tempo comes from Detect BPM or is typed.

## Inputs

- **a** (`Audio`)
- **b** (`Audio`)
- **bpm** (`Float`, default 120.0)
- **first_beat** (`Float`, default 0.0): Seconds of the first beat of a.
- **align** (`String`, default bar)
- **beats_per_bar** (`Int`, default 4)
- **crossfade_beats** (`Float`, default 1.0)

## Outputs

- **audio** (`Audio`)
- **join_at** (`Float`)

Node type `graft.music@1.0/BeatConcat`, category `music/tools`.

# Detect BPM

Estimate the tempo of a clip and track its beats: BPM, the first beat's time, the beat times (seconds, comma separated) and a 0..1 confidence. Half and double tempo are the usual ambiguities; the range limits them.

## Inputs

- **audio** (`Audio`)
- **min_bpm** (`Float`, default 60.0)
- **max_bpm** (`Float`, default 200.0)

## Outputs

- **bpm** (`Float`)
- **first_beat** (`Float`)
- **beats** (`String`)
- **confidence** (`Float`)

Node type `graft.music@1.0/DetectBPM`, category `music/tools`.

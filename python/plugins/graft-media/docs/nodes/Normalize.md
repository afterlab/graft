# Normalize audio

Scale to a peak level (dBFS) or an integrated loudness (LUFS, ITU-R BS.1770-4). In LUFS mode the gain is lowered when the true peak would pass the ceiling. Silence is passed on unchanged.

## Inputs

- **audio** (`Audio`)
- **mode** (`String`, default lufs)
- **target** (`Float`, default -16.0): dBFS (peak) or LUFS (lufs).
- **True-peak ceiling (dBTP)** (`Float`, default -1.0): lufs mode only.

## Outputs

- **audio** (`Audio`)
- **Applied gain (dB)** (`Float`)

Node type `graft.media@1.0/Normalize`, category `audio/edit`.

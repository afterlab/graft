# Fade audio

Fade the start in and the end out (seconds; clamped to the clip length).

## Inputs

- **audio** (`Audio`)
- **fade_in** (`Float`, default 0.0): Length of the fade at the start, in seconds (0 = none).
- **fade_out** (`Float`, default 0.0): Length of the fade at the end, in seconds (0 = none).
- **curve** (`String`, default equal_power)

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/Fade`, category `audio/edit`.

# Crossfade audio

A, then B, with the end of A fading into the start of B over the given seconds (clamped to the shorter clip).

## Inputs

- **a** (`Audio`)
- **b** (`Audio`)
- **seconds** (`Float`, default 1.0): Length of the overlap in seconds.
- **curve** (`String`, default equal_power)

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/Crossfade`, category `audio/edit`.

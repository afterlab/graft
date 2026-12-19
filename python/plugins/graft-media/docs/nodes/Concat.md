# Concat audio

Play the clips one after another, optionally overlapping each junction with a crossfade (the total is shorter by the overlaps). Clips are brought to the first one's sample rate.

## Inputs

- **audios** (`List<Audio>`)
- **crossfade** (`Float`, default 0.0): Seconds of overlap at each junction.
- **curve** (`String`, default equal_power)

## Outputs

- **audio** (`Audio`)
- **duration** (`Float`)

Node type `graft.media@1.0/Concat`, category `audio/edit`.

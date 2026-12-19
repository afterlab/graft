# Mix audio

Play A and B together: B starts at its offset and each has its own gain in dB. The result is as long as the later end; with prevent clip, a sum above full scale is scaled down.

## Inputs

- **a** (`Audio`)
- **b** (`Audio`)
- **Gain A (dB)** (`Float`, default 0.0)
- **Gain B (dB)** (`Float`, default 0.0)
- **Offset B** (`Float`, default 0.0)
- **Prevent clipping** (`Bool`, default true)

## Outputs

- **audio** (`Audio`)
- **duration** (`Float`)

Node type `graft.media@1.0/Mix`, category `audio/edit`.

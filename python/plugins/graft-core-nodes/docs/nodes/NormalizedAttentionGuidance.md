# NAG (normalized attention guidance)

A negative prompt that works at CFG 1 (distilled and turbo models): inside every attention layer the result is pushed away from the negative prompt's, with its size capped. Wire the result as the Sampler's positive.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`): The prompt to steer away from (its first entry).
- **scale** (`Float`, default 5.0): Extrapolation scale (1: off).
- **tau** (`Float`, default 2.5): Cap on the norm ratio to the positive.
- **alpha** (`Float`, default 0.25): Blend of the guided result.

## Outputs

- **positive** (`Conditioning<A>`)

Node type `graft.core@1.0/NormalizedAttentionGuidance`, category `sampling/guidance`.

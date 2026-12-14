# Perp-Neg

Use only the part of the negative prompt that does not overlap the positive one (relative to the empty prompt). Wire the result as the Sampler's positive, keep the negative; needs CFG above 1.

## Inputs

- **positive** (`Conditioning<A>`)
- **empty** (`Conditioning<A>`): The empty prompt, encoded with the same encoder.
- **neg_scale** (`Float`, default 1.0)

## Outputs

- **positive** (`Conditioning<A>`)

Node type `graft.core@1.0/PerpNegGuidance`, category `sampling/guidance`.

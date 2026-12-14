# PAG (perturbed-attention guidance)

One more conditional pass per step with the self-attention of some layers replaced by identity; the result is pushed away from it. Works with or without CFG.

## Inputs

- **model** (`Model<A>`)
- **scale** (`Float`, default 3.0)
- **layers** (`String`, default auto, advanced): auto (a UNet's mid block, else the middle layer), mid, or a comma list of self-attention layer indexes (negative: from the end).

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/PerturbedAttentionGuidance`, category `sampling/guidance`.

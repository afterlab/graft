# CFG-Zero*

Scale the unconditional prediction by its least-squares fit to the conditional one before CFG, and give the first steps a zero prediction (flow models). Needs a negative prompt and CFG above 1.

## Inputs

- **model** (`Model<A>`)
- **zero_init_steps** (`Int`, default 1): Steps at the start with a zero prediction.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/CFGZeroStar`, category `sampling/guidance`.

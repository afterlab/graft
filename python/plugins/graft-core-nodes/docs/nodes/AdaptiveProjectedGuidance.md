# APG (adaptive projected guidance)

Replace the CFG difference by its part orthogonal to the conditional prediction (plus eta times the parallel part), with momentum and a norm cap: high CFG without the over-saturation. Needs a negative prompt and CFG above 1.

## Inputs

- **model** (`Model<A>`)
- **eta** (`Float`, default 1.0): Weight of the parallel part (0 drops it).
- **norm_threshold** (`Float`, default 5.0): Cap on the norm of the guidance difference (0: no cap).
- **momentum** (`Float`, default -0.5): Running-average weight of the previous steps' difference (negative pushes away from them).

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/AdaptiveProjectedGuidance`, category `sampling/guidance`.

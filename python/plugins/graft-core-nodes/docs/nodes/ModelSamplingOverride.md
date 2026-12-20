# Model sampling override

Override how a model is sampled: its prediction (eps, v, v with zero terminal SNR, flow) and, for flow models, the time shift (none, fixed mu, dynamic by image size, or the SD3 / Wan sigma shift). auto keeps the model's own. Changes the descriptor only.

## Inputs

- **model** (`Model<A>`)
- **prediction** (`String`, default auto)
- **shift_mode** (`String`, default auto)
- **shift** (`Float`, default 3.0): mu when the mode is fixed; the sigma shift s when it is sigma_shift.
- **base_shift** (`Float`, default 0.5, advanced)
- **max_shift** (`Float`, default 1.15, advanced)

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/ModelSamplingOverride`, category `sampling/schedulers`.

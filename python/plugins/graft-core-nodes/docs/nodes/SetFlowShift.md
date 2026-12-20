# Set flow shift

Override a flow model's time shift: dynamic (mu linear in image tokens from base_shift at 256 to max_shift at 4096), fixed (mu = shift at every size) or sigma_shift (Wan / SD3 style: sigma = s t / (1 + (s - 1) t) with s = shift). Changes the descriptor only.

## Inputs

- **model** (`Model<A>`)
- **shift_mode** (`String`, default dynamic)
- **base_shift** (`Float`, default 0.5)
- **max_shift** (`Float`, default 1.15)
- **shift** (`Float`, default 1.15): mu when the mode is fixed; the sigma shift s when it is sigma_shift.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.2/SetFlowShift`, category `sampling/schedulers`.

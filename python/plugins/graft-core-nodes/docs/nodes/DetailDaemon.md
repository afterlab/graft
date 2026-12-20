# Detail daemon

Adds or removes fine detail: for the sampling progress between start_percent and end_percent the network is told a lower sigma than the step really has (positive amount), so it keeps detail instead of smoothing it. The adjustment rises to the amount at the bias point and falls again; offsets set its value outside the window ends, exponent shapes the ramps, smooth eases them, fade scales it down. Works for discrete and flow families. An amount of 0 leaves the model unchanged. The image shows the curve over the run.

## Inputs

- **model** (`Model<A>`)
- **detail_amount** (`Float`, default 0.1)
- **start_percent** (`Float`, default 0.2): Where it begins, as a fraction of the sampling progress (0 = first step).
- **end_percent** (`Float`, default 0.8): Where it ends, as a fraction of the sampling progress (1 = last step).
- **bias** (`Float`, default 0.5)
- **exponent** (`Float`, default 1.0, advanced)
- **start_offset** (`Float`, default 0.0, advanced)
- **end_offset** (`Float`, default 0.0, advanced)
- **fade** (`Float`, default 0.0, advanced): Scales the whole effect down: 0 = full, 1 = none.
- **smooth** (`Bool`, default true, advanced)

## Outputs

- **model** (`Model<A>`)
- **curve** (`Image`)

Node type `graft.core@1.1/DetailDaemon`, category `sampling/sigmas`.

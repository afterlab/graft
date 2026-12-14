# Detail Daemon

Adds or removes fine detail: for the sampling progress between start and end the network is told a lower sigma than the step really has (positive amount), so it keeps detail instead of smoothing it. The adjustment rises to the amount at the bias point and falls again; offsets set its value outside the window ends, exponent shapes the ramps, smooth eases them, fade scales it down. Works for discrete and flow families. An amount of 0 leaves the model unchanged. The image shows the curve over the run.

## Inputs

- **model** (`Model<A>`)
- **detail_amount** (`Float`, default 0.1)
- **start** (`Float`, default 0.2)
- **end** (`Float`, default 0.8)
- **bias** (`Float`, default 0.5)
- **exponent** (`Float`, default 1.0, advanced)
- **start_offset** (`Float`, default 0.0, advanced)
- **end_offset** (`Float`, default 0.0, advanced)
- **fade** (`Float`, default 0.0, advanced)
- **smooth** (`Bool`, default true, advanced)

## Outputs

- **model** (`Model<A>`)
- **curve** (`Image`)

Node type `graft.core@1.0/DetailDaemon`, category `sampling/sigmas`.

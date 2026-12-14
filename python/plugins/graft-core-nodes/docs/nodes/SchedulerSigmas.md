# Scheduler sigmas

The sigma list a Sampler would build for this model, scheduler, step count and denoise, as a list to edit (split, multiply) and wire into the Sampler's sigmas input. Flow models give t in [0, 1]. Resolution-dependent flow shifts use the width and height given here.

## Inputs

- **model** (`Model<A>`)
- **scheduler** (`String`, default normal)
- **steps** (`Int`, default 28)
- **denoise** (`Float`, default 1.0)
- **width** (`Int`, default 1024, advanced)
- **height** (`Int`, default 1024, advanced)

## Outputs

- **sigmas** (`List<Float>`)

Node type `graft.core@1.0/SchedulerSigmas`, category `sampling/sigmas`.

# Split sigmas

Cut a sigma list at a step: `high` holds the first steps up to and including the split value, `low` the rest from that value on (both share it), so two samplers can run the two halves.

## Inputs

- **sigmas** (`List<Float>`)
- **step** (`Int`, default 10)

## Outputs

- **high** (`List<Float>`)
- **low** (`List<Float>`)

Node type `graft.core@1.0/SplitSigmas`, category `sampling/sigmas`.

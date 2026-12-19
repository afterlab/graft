# FreeU (SD 1.x, SDXL)

UNet models: scale the up-stage backbone features (b1, b2) and damp the low frequencies of their skip features (s1, s2). SDXL 1.3 / 1.4 / 0.9 / 0.2; SD 1.5 1.5 / 1.6 / 0.9 / 0.2.

## Inputs

- **model** (`Model<A>`)
- **b1** (`Float`, default 1.3)
- **b2** (`Float`, default 1.4)
- **s1** (`Float`, default 0.9)
- **s2** (`Float`, default 0.2)

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/FreeU`, category `sampling/guidance`.

# SAG (self-attention guidance, SD 1.x and SDXL)

UNet models: blur the regions the mid-block self-attention looks at, predict again there and push the result away from that blurred prediction.

## Inputs

- **model** (`Model<A>`)
- **scale** (`Float`, default 0.5)
- **blur_sigma** (`Float`, default 2.0)

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/SelfAttentionGuidance`, category `sampling/guidance`.

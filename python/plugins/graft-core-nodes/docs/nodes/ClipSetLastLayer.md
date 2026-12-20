# Set CLIP last layer

Which text-encoder layer feeds the conditioning (the clip skip setting): -1 is the last layer, -2 the penultimate (the SDXL default; SD 1.5 defaults to -1, clip skip 2 is -2). Changes the descriptor only; the weights stay shared.

## Inputs

- **Text encoder** (`Clip<A>`)
- **last_layer** (`Int`, default -2)

## Outputs

- **Text encoder** (`Clip<A>`)

Node type `graft.core@1.0/ClipSetLastLayer`, category `loaders/text-encoders`.

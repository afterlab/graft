# Seamless tiling

Make a model's pictures tile: the left and right edges, the top and bottom edges, or both join without a seam. For Qwen-Image (also Edit and Layered) and MiniMax H3-Image. Use Seamless tiling (VAE) on the VAE too. A picture given as a reference wraps when it has the size of the result. A ControlNet patch beside the model does not wrap.

## Inputs

- **model** (`Model<A>`)
- **Tile left to right** (`Bool`, default true): The left and right edges join.
- **Tile top to bottom** (`Bool`, default true): The top and bottom edges join.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/SeamlessTiling`, category `sampling/advanced`.

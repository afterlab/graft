# Compile model

Compile the repeated blocks of this model with torch.compile for faster steps: blocks compiles one function per block class and reuses it, off leaves the model alone. The first run pays the compile time (cached on disk afterwards); a block that does not compile, or a machine without Triton, runs eager and says so in the log. Pictures can differ slightly from uncompiled ones at the same seed: each step rounds a little differently, and few-step (turbo) models turn that into visible changes in small and background details. Compiled runs repeat exactly. Wins over the worker setting. Changes the descriptor only; the weights stay shared.

## Inputs

- **model** (`Model<A>`)
- **mode** (`String`, default blocks)
- **dynamic** (`Bool`, default true, advanced): Compile for any size and frame count, so a new size does not recompile.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/CompileModel`, category `sampling/advanced`.

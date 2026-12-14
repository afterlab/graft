# Model attention

Choose the attention backend for this model: auto (SageAttention when installed and the call suits it, else PyTorch sdpa), sdpa, sage or flash. A call the backend cannot take (mask, fp32, head size, CPU) runs on sdpa. Wins over the worker setting. Changes the descriptor only; the weights stay shared.

## Inputs

- **model** (`Model<A>`)
- **backend** (`String`, default auto)

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/ModelAttention`, category `sampling/advanced`.

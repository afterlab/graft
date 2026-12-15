# Set

Gives the value on its input a name; every Get of that name in this graph (not across subgraph boundaries) reads it, as if wired. Resolved by the compiler into direct links: nothing runs.

## Inputs

- **name** (`String`, default "")
- **value** (`T`)

Node type `graft.std@1.0/Set`, category `utils/flow`.

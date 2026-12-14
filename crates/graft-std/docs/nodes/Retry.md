# Retry

Runs the body with seed + attempt until it accepts; effect nodes run only for the accepted attempt.

## Inputs

- **max_attempts** (`Int`, default 3)
- **seed** (`Seed`, default {"mode": "random", "value": 0})

## Outputs

- **attempts** (`Int`)

Node type `graft.flow@1.0/Retry`, category `utils/flow`.

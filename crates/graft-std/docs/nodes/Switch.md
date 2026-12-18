# Switch

Passes on the value that index picks, counted from 0; only that input is evaluated.

## Inputs

- **index** (`Int`, default 0)
- **values** (`T`): "Index 0" is the first one, the one that index 0 picks. The "Add value" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up. An empty one may stay while index does not pick it.

## Outputs

- **value** (`T`)

Node type `graft.std@1.0/Switch`, category `utils/logic`.

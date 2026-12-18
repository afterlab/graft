# Combine conditioning

Several conditionings as one: every entry is evaluated at sampling and the predictions are averaged by their strengths.

## Inputs

- **items** (`Conditioning<A>`): The "Add item" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up. At least two are needed. An empty one is left out.

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ConditioningCombine`, category `conditioning/combine`.

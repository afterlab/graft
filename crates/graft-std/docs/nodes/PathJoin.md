# Path join

Joins path parts with /; \ is read as /, and an absolute part (/x or C:/x) starts over. Paths are plain text, so graphs give the same result on every system.

## Inputs

- **parts** (`String`): The "Add part" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up. An empty one is left out.

## Outputs

- **path** (`String`)

Node type `graft.std@1.0/PathJoin`, category `utils/path`.

# Image batch

Join images and batches into one batch, in input order. Images of another size are resized to the first.

## Inputs

- **items** (`Image`): The "Add image" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up. An empty one is left out.

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/ImageBatch`, category `image/batch`.

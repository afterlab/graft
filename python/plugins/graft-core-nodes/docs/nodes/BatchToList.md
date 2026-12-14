# Batch to list

Turn a batch (images, masks or latents) into a list with one item per batch entry, so downstream nodes run once per entry.

## Inputs

- **batch** (`T`)

## Outputs

- **items** (`List<T>`)

Node type `graft.core@1.0/BatchToList`, category `image/batch`.

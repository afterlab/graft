# Pick

Stops the run at a batch so you can choose. The candidates show on the node; with nothing picked, Pick and the nodes after it do not run. Pick one or more (their numbers, 1 = the first) and run again: everything before Pick comes from the cache and the picked images go on as a batch.

## Inputs

- **images** (`Image`): The candidates: an image batch.
- **pick** (`String`, default ""): Candidate numbers to pass on, 1 = the first: 3, or 2, 5, or 1-3. Empty: the run stops here and shows the candidates.

## Outputs

- **image** (`Image`)
- **candidates** (`List<File<image/png>>`)

Node type `graft.std@1.0/Pick`, category `utils/flow`.

# Compare images

Show image batch A against image batch B in a compare viewer (wipe, side by side, difference or onion skin). The batches are paired by index and the shorter one repeats its last image. B is not resized: the viewer aligns both at the top left and reports a size difference.

## Inputs

- **a** (`Image`)
- **b** (`Image`)
- **mode** (`String`, default wipe)

## Outputs

- **a** (`List<File<image/png>>`)
- **b** (`List<File<image/png>>`)

Node type `graft.media@1.0/CompareImages`, category `preview/compare`.

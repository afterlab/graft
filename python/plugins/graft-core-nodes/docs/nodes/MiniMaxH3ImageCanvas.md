# Canvas (MiniMax H3-Image)

The empty latent MiniMax H3-Image generates on. An image smaller than min_megapixels is generated on a larger canvas of the same aspect (the release renders at 4 MP and more) and resized back: scale the decoded image to width x height (the outputs) with Scale image. Canvas sides are multiples of 32.

## Inputs

- **width** (`Int`, default 2048)
- **height** (`Int`, default 2048)
- **min_megapixels** (`Float`, default 4.19, advanced): Smallest area generated at; 0.001 generates at the requested size.
- **batch** (`Int`, default 1)

## Outputs

- **latent** (`Latent<h3_image>`)
- **width** (`Int`)
- **height** (`Int`)

Node type `graft.core@1.0/MiniMaxH3ImageCanvas`, category `latent`.

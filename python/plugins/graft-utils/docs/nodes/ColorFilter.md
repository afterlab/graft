# Color filter

Sepia, grayscale or hard black-and-white (threshold 128), mixed with the original by intensity. For a correction, use Adjust colors.

## Inputs

- **image** (`Image`)
- **filter type** (`String`, default sepia)
- **intensity** (`Float`, default 1.0): Share of the result, 0 to 1 (0 = the original).

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/ColorFilter`, category `image/effects`.

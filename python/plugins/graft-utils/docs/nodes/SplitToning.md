# Split toning

Tint the highlights and the shadows with different colours. Pixels whose luminance is above the balance are highlights, the rest are shadows; intensity is how far each pixel moves to its tint.

## Inputs

- **image** (`Image`)
- **highlight color** (`String`, default warm)
- **shadow color** (`String`, default cool)
- **intensity** (`Float`, default 0.3): Strength of the tint, 0 to 1.
- **balance** (`Float`, default 0.5)

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/SplitToning`, category `image/adjust`.

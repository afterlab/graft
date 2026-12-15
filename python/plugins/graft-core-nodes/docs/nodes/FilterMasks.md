# Filter masks

Keep some of a list of masks and put them in order. `min_area` and `max_area` are fractions of the image (a mask's pixels above 0.5); with labels, `keep_labels` keeps only the listed names and `drop_labels` removes them (comma separated, case-insensitive). `order` sorts by area (largest first), left to right, top to bottom or by score (highest first); `limit` keeps the first N (0 keeps all). Labels and scores are filtered with the masks.

## Inputs

- **masks** (`List<Mask>`)
- **labels** (`List<String>`, optional)
- **scores** (`List<Float>`, optional)
- **min_area** (`Float`, default 0.0)
- **max_area** (`Float`, default 1.0)
- **keep_labels** (`String`, default ""): Comma separated labels to keep; empty keeps all.
- **drop_labels** (`String`, default ""): Comma separated labels to remove.
- **order** (`String`, default left_right)
- **limit** (`Int`, default 0)

## Outputs

- **masks** (`List<Mask>`)
- **labels** (`List<String>`)
- **scores** (`List<Float>`)
- **count** (`Int`)

Node type `graft.core@1.0/FilterMasks`, category `mask`.

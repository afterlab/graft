# Dodge and burn

Lighten (dodge) or darken (burn) the image, optionally only where a mask is set and only in the shadows, midtones or highlights. Dodge is a colour dodge and burn a colour burn, so both keep hue and never clip abruptly; `amount` 1 is a strong move.

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional)
- **mode** (`String`, default dodge)
- **amount** (`Float`, default 0.3): How strong the move is, 0 to 1.
- **range** (`String`, default midtones)

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/DodgeBurn`, category `image/adjust`.

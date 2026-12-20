# Levels

Input black point, white point and gamma: (x - black) / (white - black), clipped to 0..1, then x ** (1 / gamma). For a free tone curve, use Curves.

## Inputs

- **image** (`Image`)
- **black point** (`Float`, default 0.0)
- **white point** (`Float`, default 1.0)
- **gamma** (`Float`, default 1.0)

## Outputs

- **image** (`Image`)

Node type `graft.utils@1.0/SimpleLevels`, category `image/adjust`.
